"""Camera web server: the live camera as MJPEG, inside the running service.

The camera is exclusive (one process may open it), so the stream is served from
the service that already owns it instead of a second process. Every client shares
one JPEG per camera frame; with no client connected nothing is encoded.

Routes:
  /              page with the stream and what Kogane sees
  /stream.mjpg   multipart MJPEG (``?boxes=0`` hides detection boxes)
  /snapshot.jpg  one JPEG of the newest frame (``?boxes=0`` likewise)
  /status.json   frame/client counts, view description, battery and distance,
                 plus the "ui" status rows (mood/face/motion/...) shown on the page and
                 the inner state's drives ("affect": energy, company, boredom, 0..1)
  POST /sleep    put Kogane to bed (servos rest, then power off); needs the
                 ``X-Kogane: sleep`` header so a foreign page cannot trigger it
  GET /mic       WebSocket for push-to-talk: text "hello <rate>", "down", "up";
                 binary frames are mono int16 PCM at that rate while held

With ``tls_dir`` the page is served over HTTPS (self-signed, made once): browsers
only hand out the mic on secure pages.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import ssl
import subprocess
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ..hal.interfaces import Camera, SensorReading

if TYPE_CHECKING:
    import numpy as np
    from aiohttp import web

    from ..perception.detectors import Detection
    from ..voice.remote_mic import RemoteMic

BOUNDARY = "frame"

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kogane camera</title>
<style>
  :root { color-scheme: light dark; font-family: system-ui, sans-serif; }
  body { margin: 0; padding: 16px; display: grid; gap: 16px; justify-items: center;
         grid-template-columns: minmax(0, 1fr); }
  #main, #side { display: grid; gap: 12px; justify-items: center; align-content: start;
                 width: 100%; min-width: 0; }
  #main { grid-template-columns: minmax(0, 1fr); }
  img { max-width: 100%; height: auto; border-radius: 8px; background: #000; }
  /* wide screens: camera left, as large as the window allows; details right */
  @media (min-width: 900px) {
    body { grid-template-columns: minmax(0, 1fr) 380px; align-items: start;
           justify-items: stretch; max-width: 1800px; margin: 0 auto; }
    img { max-height: calc(100vh - 80px); width: auto; }
    #side { justify-items: stretch; position: sticky; top: 16px; }
    #stats { justify-content: space-between; }
  }
  #view { font-size: 15px; opacity: .8; min-height: 1.3em; }
  #panel { display: grid; gap: 4px; width: 100%; max-width: 420px; }
  #panel .row { display: flex; justify-content: space-between; gap: 16px;
                padding: 4px 10px; border-radius: 6px; background: rgba(127, 127, 127, .14); }
  #panel .k { opacity: .6; }
  #panel .v { font-weight: 600; text-align: right; overflow-wrap: anywhere; }
  #stats { display: flex; gap: 24px; font-size: 15px; font-variant-numeric: tabular-nums; }
  #stats b { font-size: 20px; }
  .low { color: #d33; }
  #tools { width: 100%; max-width: 420px; max-height: 16em; overflow: auto; margin: 0;
           padding: 8px 10px; border-radius: 8px; background: rgba(127, 127, 127, .12);
           font: 11px/1.45 ui-monospace, Menlo, monospace; white-space: pre-wrap; }
  #drives { display: grid; gap: 4px; width: 100%; max-width: 420px; }
  #drives .row { display: grid; grid-template-columns: 9em 1fr 3em; align-items: center; gap: 10px;
                 padding: 4px 10px; border-radius: 6px; background: rgba(127, 127, 127, .14); }
  #drives .k { opacity: .6; }
  #drives .v { text-align: right; font-variant-numeric: tabular-nums; }
  #drives .bar { height: 8px; border-radius: 4px; background: rgba(127, 127, 127, .25); }
  #drives .bar i { display: block; height: 100%; border-radius: 4px; background: #4a9eff;
                   transition: width .8s; }
  label { font-size: 14px; }
  #sleep { font: inherit; padding: 8px 18px; border-radius: 8px; border: 1px solid #d33;
           background: transparent; color: #d33; cursor: pointer; }
  #sleep:disabled { opacity: .5; cursor: default; }
  #ptt { font: inherit; font-size: 18px; font-weight: 600; width: 100%; max-width: 420px;
         padding: 22px; border-radius: 14px; border: 2px solid #4a9eff; color: #4a9eff;
         background: transparent; cursor: pointer; touch-action: none; user-select: none;
         -webkit-user-select: none; -webkit-touch-callout: none; }
  #ptt.on { background: #4a9eff; color: #fff; }
  #ptt-hint { font-size: 13px; opacity: .7; max-width: 420px; text-align: center; }
</style></head><body>
<div id="main">
<img id="cam" src="stream.mjpg" alt="camera stream">
<div id="view"></div>
<label><input type="checkbox" id="boxes" checked> detection boxes</label>
</div>
<div id="side">
<button id="ptt" hidden>Hold to talk</button>
<div id="ptt-hint" hidden></div>
<div id="stats">
  <span>battery <b id="bat">–</b></span>
  <span>distance <b id="dist">–</b></span>
</div>
<div id="panel">
  <div class="row"><span class="k">Mood</span><span class="v" id="ui-mood">—</span></div>
  <div class="row"><span class="k">Activity</span><span class="v" id="ui-activity">—</span></div>
  <div class="row"><span class="k">Face</span><span class="v" id="ui-face">—</span></div>
  <div class="row"><span class="k">Motion</span><span class="v" id="ui-motion">—</span></div>
  <div class="row"><span class="k">Status</span><span class="v" id="ui-status">—</span></div>
  <div class="row"><span class="k">Heard</span><span class="v" id="ui-heard">—</span></div>
  <div class="row"><span class="k">Latency</span><span class="v" id="ui-latency">—</span></div>
  <div class="row"><span class="k">Mic</span><span class="v" id="ui-mic">—</span></div>
</div>
<div id="drives" hidden></div>
<pre id="tools" hidden></pre>
<button id="sleep" hidden>Shut down</button>
</div>
<script>
  const $ = id => document.getElementById(id);
  const DRIVES = [["energy", "Energy"], ["social", "Wants company"], ["boredom", "Bored"],
                  ["happy", "Happy"], ["arousal", "Lively"]];
  for (const [k, title] of DRIVES)
    $("drives").insertAdjacentHTML("beforeend", `<div class="row"><span class="k">${title}</span>`
      + `<span class="bar"><i id="d-${k}"></i></span><span class="v" id="dv-${k}"></span></div>`);
  const cam = $("cam"), view = $("view");
  document.getElementById("boxes").onchange = e =>
    cam.src = "stream.mjpg" + (e.target.checked ? "" : "?boxes=0") + "#" + Date.now();
  async function poll() {
    try {
      const s = await (await fetch("status.json")).json();
      view.textContent = s.in_view || "";
      const ui = s.ui || {};
      for (const k of ["mood", "activity", "face", "motion", "status", "heard", "latency",
                       "mic"])
        $("ui-" + k).textContent = ui[k] || "—";
      const b = s.battery_pct;
      $("bat").textContent = b == null ? "–" : `${b} % (${s.battery_v.toFixed(2)} V)`;
      $("bat").className = b != null && b <= 20 ? "low" : "";
      $("sleep").hidden = !s.can_sleep;
      showPtt(s.push_to_talk);
      $("dist").textContent = s.distance_cm == null ? "–" : `${Math.round(s.distance_cm)} cm`;
      const tools = s.tools || [];
      $("tools").hidden = !tools.length;
      const text = tools.join("\n");
      if ($("tools").textContent !== text) {
        $("tools").textContent = text;
        $("tools").scrollTop = $("tools").scrollHeight;
      }
      const a = s.affect;
      $("drives").hidden = !a;
      if (a) {
        a.happy = (a.valence + 1) / 2;  // -1..1 -> 0..1
        for (const [k] of DRIVES) {
          const pct = Math.round(100 * Math.max(0, Math.min(1, a[k])));
          $("d-" + k).style.width = pct + "%";
          $("dv-" + k).textContent = pct + " %";
        }
      }
    } catch { view.textContent = "service unreachable"; }
  }
  $("sleep").onclick = async e => {
    if (!confirm("Put Kogane to bed and switch it off?")) return;
    e.target.disabled = true;
    try {
      const r = await fetch("sleep", { method: "POST", headers: { "X-Kogane": "sleep" } });
      e.target.textContent = r.ok ? "Going to sleep…" : "Shut down failed";
    } catch { e.target.textContent = "Shut down failed"; }
  };
  // ---- push-to-talk: this device's mic -> the robot (browser echo/noise cancelling)
  const ptt = $("ptt"), hint = $("ptt-hint");
  let mic = null, held = false, sending = false, preroll = [];
  const PREROLL_CHUNKS = 8;  // ~320 ms said just before pressing still counts
  function showPtt(available) {
    if (!available) { ptt.hidden = true; hint.hidden = true; return; }
    const ok = window.isSecureContext && navigator.mediaDevices;
    ptt.hidden = !ok;
    if (!ok) {
      hint.hidden = false;
      hint.textContent = "To talk from here, open this page via https://";
    }
  }
  const WORKLET = `class Tap extends AudioWorkletProcessor {
    constructor() { super(); this.buf = []; this.n = 0; }
    process(inputs) {
      const ch = inputs[0] && inputs[0][0];
      if (ch) { this.buf.push(ch.slice(0)); this.n += ch.length;
        if (this.n >= sampleRate / 25) {  // 40 ms chunks
          const out = new Int16Array(this.n); let i = 0;
          for (const b of this.buf)
            for (const v of b) out[i++] = Math.max(-1, Math.min(1, v)) * 32767;
          this.port.postMessage(out.buffer, [out.buffer]); this.buf = []; this.n = 0; } }
      return true; } }
  registerProcessor("tap", Tap);`;
  async function openMic() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: {
      echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
    const ctx = new AudioContext();
    const src = new Blob([WORKLET], { type: "text/javascript" });
    await ctx.audioWorklet.addModule(URL.createObjectURL(src));
    const node = new AudioWorkletNode(ctx, "tap");
    ctx.createMediaStreamSource(stream).connect(node);
    const scheme = location.protocol === "https:" ? "wss://" : "ws://";
    const ws = new WebSocket(scheme + location.host + "/mic");
    ws.binaryType = "arraybuffer";
    await new Promise((ok, fail) => {
      ws.onopen = ok;
      ws.onerror = () => fail(new Error("no connection"));
    });
    ws.send("hello " + ctx.sampleRate);
    ws.onclose = () => {
      stream.getTracks().forEach(t => t.stop()); ctx.close();
      mic = null; sending = false; setHeld(false); say("Connection lost, press again");
    };
    node.port.onmessage = e => {
      if (sending) { if (ws.readyState === 1) ws.send(e.data); }
      else { preroll.push(e.data); if (preroll.length > PREROLL_CHUNKS) preroll.shift(); }
    };
    return { ctx, ws, stream };
  }
  function say(text) { hint.textContent = text; hint.hidden = !text; }
  function setHeld(on) {
    held = on; ptt.classList.toggle("on", on);
    ptt.textContent = on ? "Listening… release to send" : "Hold to talk";
  }
  async function down(e) {
    e.preventDefault();
    if (held) return;
    try {
      if (!mic) {  // first press: permission prompt and connection, then hold again
        say("Allow the microphone, then hold again");
        mic = await openMic();
        say("");
        return;
      }
      await mic.ctx.resume();
      mic.ws.send("down");
      for (const c of preroll) mic.ws.send(c);
      preroll = [];
      sending = true;
      setHeld(true);
    } catch (err) { mic = null; say("Microphone unavailable: " + err.message); }
  }
  function up(e) {
    if (e) e.preventDefault();
    if (!held) return;
    setHeld(false);
    // the last chunk is still in the worklet; keep sending a moment before closing the turn
    setTimeout(() => {
      sending = false;
      if (mic && mic.ws.readyState === 1) mic.ws.send("up");
    }, 100);
  }
  ptt.addEventListener("pointerdown", down);
  for (const ev of ["pointerup", "pointercancel", "pointerleave"]) ptt.addEventListener(ev, up);
  ptt.addEventListener("contextmenu", e => e.preventDefault());
  document.addEventListener("keydown", e => {
    if (e.code === "Space" && !e.repeat && !ptt.hidden && e.target === document.body) down(e);
  });
  document.addEventListener("keyup", e => { if (e.code === "Space") up(e); });
  document.addEventListener("visibilitychange", () => { if (document.hidden) up(); });

  poll(); setInterval(poll, 1000);
</script></body></html>
"""


def draw_boxes(img: np.ndarray, detections: list[Detection] | None) -> np.ndarray:
    """Copy of ``img`` with normalized detection boxes and labels drawn on it."""
    import cv2

    if not detections:
        return img
    out = img.copy()
    h, w = out.shape[:2]
    thick = max(2, w // 400)
    for d in detections:
        x, y = int(d.x * w), int(d.y * h)
        cv2.rectangle(out, (x, y), (x + int(d.w * w), y + int(d.h * h)), (0, 255, 0), thick)
        cv2.putText(
            out, d.label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), thick
        )
    return out


def _encode(img: np.ndarray, max_side: int, quality: int) -> bytes | None:
    from ..hal.camera_base import encode_jpeg

    return encode_jpeg(img, max_side, quality)


def tls_context(tls_dir: Path, log: logging.Logger) -> ssl.SSLContext:
    """Server TLS context; makes a self-signed certificate on first use (needs openssl)."""
    cert, key = tls_dir / "cert.pem", tls_dir / "key.pem"
    if not (cert.exists() and key.exists()):
        tls_dir.mkdir(parents=True, exist_ok=True)
        host = socket.gethostname().split(".")[0] or "kogane"
        names = sorted({host, f"{host}.local", f"{host}.fritz.box", "localhost"})
        san = ",".join(f"DNS:{n}" for n in names) + ",IP:127.0.0.1"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256",
             "-days", "3650", "-subj", f"/CN={host}", "-addext", f"subjectAltName={san}",
             "-keyout", str(key), "-out", str(cert)],
            check=True, capture_output=True,
        )  # fmt: skip
        key.chmod(0o600)
        log.info("made a self-signed certificate for %s in %s", ", ".join(names), tls_dir)
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    return ctx


class JpegCache:
    """One JPEG per (frame seq, boxes) shared by all clients; encoded on demand."""

    def __init__(
        self,
        camera: Camera,
        detections: Callable[[], list[Detection] | None],
        max_side: int,
        quality: int,
    ) -> None:
        self._camera = camera
        self._detections = detections
        self._max_side = max_side
        self._quality = quality
        self._cache: dict[bool, tuple[int, bytes]] = {}
        self._locks = {True: asyncio.Lock(), False: asyncio.Lock()}

    async def get(self, boxes: bool) -> tuple[int, bytes] | None:
        frame = self._camera.latest()
        if frame is None:
            return None
        hit = self._cache.get(boxes)
        if hit is not None and hit[0] == frame.seq:
            return hit
        async with self._locks[boxes]:
            frame = self._camera.latest()
            if frame is None:
                return None
            hit = self._cache.get(boxes)
            if hit is not None and hit[0] == frame.seq:
                return hit
            dets = self._detections() if boxes else None
            img = frame.main

            def work() -> bytes | None:
                return _encode(draw_boxes(img, dets), self._max_side, self._quality)

            jpeg = await asyncio.to_thread(work)
            if jpeg is None:
                return None
            self._cache[boxes] = (frame.seq, jpeg)
            return self._cache[boxes]


class CameraWebServer:
    def __init__(
        self,
        camera: Camera,
        *,
        host: str = "0.0.0.0",
        port: int = 8080,
        fps: float = 10.0,
        max_side: int = 960,
        quality: int = 75,
        detections: Callable[[], list[Detection] | None] = lambda: None,
        view: Callable[[], str] = lambda: "",
        ui_state: Callable[[], dict[str, str]] | None = None,
        affect: Callable[[], dict[str, float] | None] | None = None,
        tools: Callable[[], list[str]] | None = None,
        sensors: Callable[[], Awaitable[SensorReading]] | None = None,
        on_sleep: Callable[[], None] | None = None,
        remote_mic: RemoteMic | None = None,
        tls_dir: Path | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        self._remote_mic = remote_mic
        self._tls_dir = tls_dir
        self.host = host or None  # "" / None = every interface, IPv4 and IPv6
        self.port = port
        self._period = 1.0 / fps if fps > 0 else 0.0
        self._view = view
        self._ui_state = ui_state
        self._affect = affect
        self._tools = tools
        self._sensors = sensors
        self._on_sleep = on_sleep
        self._log = log or logging.getLogger("shikigami.webcam")
        self._camera = camera
        self._jpegs = JpegCache(camera, detections, max_side, quality)
        self._runner: web.AppRunner | None = None
        self._clients = 0
        self._stopping = asyncio.Event()

    @property
    def clients(self) -> int:
        return self._clients

    def make_app(self) -> web.Application:
        from aiohttp import web

        app = web.Application()
        app.router.add_get("/", self._index)
        app.router.add_get("/stream.mjpg", self._stream)
        app.router.add_get("/snapshot.jpg", self._snapshot)
        app.router.add_get("/status.json", self._status)
        app.router.add_post("/sleep", self._sleep)
        app.router.add_get("/mic", self._mic)
        return app

    async def start(self) -> None:
        from aiohttp import web

        self._stopping.clear()
        ssl_ctx = None
        if self._tls_dir is not None:
            ssl_ctx = await asyncio.to_thread(tls_context, self._tls_dir, self._log)
        runner = web.AppRunner(self.make_app(), access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port, ssl_context=ssl_ctx)
        try:
            await site.start()
        except OSError:
            await runner.cleanup()
            raise
        self._runner = runner
        scheme = "https" if ssl_ctx is not None else "http"
        self._log.info("camera stream: %s://%s:%d/", scheme, self.host or "*", self.port)

    async def stop(self) -> None:
        self._stopping.set()
        runner, self._runner = self._runner, None
        if runner is not None:
            await runner.cleanup()

    @staticmethod
    def _want_boxes(request: web.Request) -> bool:
        return request.query.get("boxes", "1") not in ("0", "false", "no")

    async def _index(self, request: web.Request) -> web.Response:
        from aiohttp import web

        return web.Response(text=PAGE, content_type="text/html")

    async def _snapshot(self, request: web.Request) -> web.Response:
        from aiohttp import web

        got = await self._jpegs.get(self._want_boxes(request))
        if got is None:
            return web.Response(status=503, text="no camera frame yet")
        return web.Response(
            body=got[1], content_type="image/jpeg", headers={"Cache-Control": "no-store"}
        )

    async def _status(self, request: web.Request) -> web.Response:
        from aiohttp import web

        frame = self._camera.latest()
        reading: SensorReading | None = None
        if self._sensors is not None:
            try:
                reading = await self._sensors()
            except Exception:
                self._log.exception("sensor read for status failed")
        dist = reading.distance_cm if reading is not None else None
        return web.json_response(
            {
                "camera": frame is not None,
                "seq": frame.seq if frame is not None else None,
                "age_s": round(time.monotonic() - frame.t, 2) if frame is not None else None,
                "size": list(frame.main.shape[1::-1]) if frame is not None else None,
                "clients": self._clients,
                "in_view": self._view(),
                "ui": self._ui_state() if self._ui_state is not None else {},
                "affect": self._affect() if self._affect is not None else None,
                "tools": self._tools() if self._tools is not None else [],
                "battery_v": reading.battery_v if reading is not None else None,
                "battery_pct": reading.battery_pct if reading is not None else None,
                "distance_cm": round(dist, 1) if dist is not None else None,
                "can_sleep": self._on_sleep is not None,
                "push_to_talk": self._remote_mic is not None and self._remote_mic.available,
            }
        )

    async def _sleep(self, request: web.Request) -> web.Response:
        from aiohttp import web

        if self._on_sleep is None:
            return web.Response(status=404, text="sleep not available")
        # A custom header forces a CORS preflight, so other sites can't POST this.
        if request.headers.get("X-Kogane") != "sleep":
            return web.Response(status=403, text="missing X-Kogane: sleep header")
        self._log.warning("sleep requested from the web page (%s)", request.remote)
        self._on_sleep()
        return web.json_response({"ok": True})

    async def _mic(self, request: web.Request) -> web.StreamResponse:
        from aiohttp import WSMsgType, web

        remote = self._remote_mic
        if remote is None:
            return web.Response(status=404, text="push-to-talk not available")
        # Browsers send Origin on WebSockets: only this page may use the robot's ears.
        origin = request.headers.get("Origin", "")
        if origin and origin.split("://", 1)[-1] != request.host:
            return web.Response(status=403, text="foreign origin")
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
        await ws.prepare(request)
        owner = object()
        rate = 48000
        self._log.info("push-to-talk client connected (%s)", request.remote)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    await remote.audio(owner, msg.data, rate)
                elif msg.type == WSMsgType.TEXT:
                    cmd, _, arg = msg.data.partition(" ")
                    if cmd == "hello" and arg.isdigit() and 8000 <= int(arg) <= 192000:
                        rate = int(arg)
                    elif cmd == "down":
                        await remote.press(owner)
                    elif cmd == "up":
                        await remote.release(owner)
        finally:
            await remote.release(owner)  # tab closed mid-press: end the turn anyway
            self._log.info("push-to-talk client gone (%s)", request.remote)
        return ws

    async def _stream(self, request: web.Request) -> web.StreamResponse:
        from aiohttp import web

        boxes = self._want_boxes(request)
        resp = web.StreamResponse(
            headers={
                "Content-Type": f"multipart/x-mixed-replace; boundary={BOUNDARY}",
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
            }
        )
        await resp.prepare(request)
        self._clients += 1
        last_seq = -1
        try:
            while not self._stopping.is_set():
                started = time.monotonic()
                got = await self._jpegs.get(boxes)
                if got is not None and got[0] != last_seq:
                    last_seq, jpeg = got
                    await resp.write(
                        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        + jpeg
                        + b"\r\n"
                    )
                wait = max(0.02, self._period - (time.monotonic() - started))
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._stopping.wait(), wait)
        except ConnectionResetError:
            pass  # viewer closed the tab
        finally:
            self._clients -= 1
        return resp


__all__ = ["CameraWebServer", "JpegCache", "draw_boxes"]
