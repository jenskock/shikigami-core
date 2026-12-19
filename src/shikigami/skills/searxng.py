"""Web search: SearXNG, run by the app itself, plus the ``web_search`` tool.

SearXNG is a metasearch engine: it asks a few search engines (DuckDuckGo, Brave, ...)
and returns their results as JSON, no account or key. ``scripts/setup-searxng.sh``
installs it into ``.searxng/`` (its own venv); the app starts it as a child process
bound to 127.0.0.1, on the Mac for the sim and on the Pi in production, and stops it
again on exit. ``skills.web_search.url`` points at another instance instead.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import signal
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from ..config import REPO_ROOT, WebSearchConfig

SEARXNG_DIR = REPO_ROOT / ".searxng"
START_TIMEOUT_S = 30.0  # the Pi needs a few seconds to import it

DESCRIPTION = (
    "Search the web for current or factual things you don't know: news, opening hours, "
    "sports results, prices, events, facts about people, places and things. Say "
    'something tiny first ("Moment, ich schau nach."), then answer in one or two '
    "sentences from the results, in your own words, without reading out web addresses. "
    "If the results don't answer it, say so. Never for the weather (search results carry "
    "no reliable numbers) or things in the house."
)
PROPERTIES = {
    "query": {
        "type": "string",
        "description": "A short search query, like you would type it, e.g. 'Öffnungszeiten "
        "Zoo Hannover'.",
    }
}


class SearxngServer:
    """SearXNG as a child process on 127.0.0.1:port."""

    def __init__(self, cfg: WebSearchConfig, log: logging.Logger | None = None) -> None:
        self._cfg = cfg
        self._log = log or logging.getLogger("shikigami.skills.searxng")
        self._proc: asyncio.subprocess.Process | None = None
        self.url = f"http://127.0.0.1:{cfg.port}"

    @staticmethod
    def python() -> Path:
        return SEARXNG_DIR / "venv" / "bin" / "python"

    async def start(self) -> bool:
        """Start it and wait until it answers. False if not installed or it fails."""
        python = self.python()
        if not python.exists():
            self._log.warning("web search off: SearXNG not installed (make setup-searxng)")
            return False
        settings = Path(self._cfg.settings)
        if not settings.is_absolute():
            settings = REPO_ROOT / settings
        env = {
            **os.environ,
            "SEARXNG_SETTINGS_PATH": str(settings),
            "SEARXNG_SECRET": secrets.token_hex(24),
            "SEARXNG_PORT": str(self._cfg.port),
            "SEARXNG_BIND_ADDRESS": "127.0.0.1",
        }
        self._proc = await asyncio.create_subprocess_exec(
            str(python),
            "-m",
            "searx.webapp",
            env=env,
            cwd=str(SEARXNG_DIR),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,  # Ctrl+C in the terminal goes to the app, not here
        )
        deadline = asyncio.get_running_loop().time() + START_TIMEOUT_S
        async with httpx.AsyncClient(timeout=1.0) as client:
            while asyncio.get_running_loop().time() < deadline:
                if self._proc.returncode is not None:
                    self._log.warning("SearXNG exited at start (code %s)", self._proc.returncode)
                    self._proc = None
                    return False
                try:
                    if (await client.get(f"{self.url}/healthz")).status_code == 200:
                        self._log.info("SearXNG running on %s (pid %d)", self.url, self._proc.pid)
                        return True
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.3)
        self._log.warning("SearXNG did not answer within %.0f s: web search off", START_TIMEOUT_S)
        await self.stop()
        return False

    async def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.returncode is not None:
            return
        proc.send_signal(signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), 5.0)
        except TimeoutError:
            proc.kill()
            await proc.wait()


class WebSearch:
    """The ``web_search`` tool: SearXNG's JSON results, trimmed for the LLM."""

    def __init__(
        self,
        cfg: WebSearchConfig,
        url: str,
        client: httpx.AsyncClient | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        self._cfg = cfg
        self._url = url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=cfg.timeout_s)
        self._log = log or logging.getLogger("shikigami.skills.web_search")

    async def close(self) -> None:
        await self._client.aclose()

    async def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "no query", "run_llm": True}
        self._log.info("web_search(%r)", query)
        try:
            r = await self._client.get(
                f"{self._url}/search",
                params={"q": query, "format": "json", "language": self._cfg.language},
            )
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            self._log.warning("web search failed: %s", exc)
            return {"ok": False, "error": "the web search is not reachable", "run_llm": True}
        results = [
            {
                "title": _clip(str(x.get("title") or ""), 120),
                "snippet": _clip(str(x.get("content") or ""), 300),
                "source": urlparse(str(x.get("url") or "")).netloc.removeprefix("www."),
            }
            for x in data.get("results", [])[: self._cfg.max_results]
        ]
        out: dict[str, Any] = {"ok": True, "query": query, "results": results, "run_llm": True}
        if answers := [str(a.get("answer", a)) for a in data.get("answers") or []]:
            out["answers"] = [_clip(a, 300) for a in answers[:2]]
        for box in (data.get("infoboxes") or [])[:1]:
            out["infobox"] = _clip(f"{box.get('infobox', '')}: {box.get('content', '')}", 400)
        if not results and "answers" not in out:
            out["note"] = "no results"
        self._log.info("web_search: %d results", len(results))
        return out


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"
