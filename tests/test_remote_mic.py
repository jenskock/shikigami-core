"""Push-to-talk from the dashboard: browser audio into the voice pipeline."""

import asyncio
import logging
import ssl
import time

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from shikigami.app.webcam import CameraWebServer, tls_context
from shikigami.voice import remote_mic as rm
from shikigami.voice.remote_mic import RemoteMic
from test_webcam import FakeCamera


def _attached() -> tuple[RemoteMic, list[bytes], list[float]]:
    mic = RemoteMic()
    got: list[bytes] = []
    levels: list[float] = []

    async def sink(pcm: bytes) -> None:
        got.append(pcm)

    mic.attach(sink, 16000, levels.append)
    return mic, got, levels


def test_audio_only_flows_while_held_and_is_resampled_to_16k():
    async def go():
        mic, got, levels = _attached()
        me = object()
        tone = (np.sin(np.arange(4800) / 10) * 8000).astype(np.int16).tobytes()  # 100 ms @ 48k
        await mic.audio(me, tone, 48000)
        assert got == [] and not mic.suppressing_local
        await mic.press(me)
        assert mic.suppressing_local
        await mic.audio(object(), tone, 48000)  # someone else's audio is ignored
        await mic.audio(me, tone, 48000)
        assert len(got) == 1 and len(got[0]) == 1600 * 2  # 100 ms at 16 kHz
        assert levels and levels[-1] > 0

    asyncio.run(go())


def test_release_sends_silence_so_the_turn_ends_then_local_mic_returns(monkeypatch):
    monkeypatch.setattr(rm, "TAIL_SECS", 0.1)

    async def go():
        mic, got, _ = _attached()
        me = object()
        await mic.press(me)
        await mic.release(me)
        assert mic.suppressing_local  # still in the tail
        await asyncio.sleep(0.25)
        assert got and all(chunk == bytes(len(chunk)) for chunk in got)
        assert len(got) == 5  # 0.1 s of 20 ms frames
        await asyncio.sleep(0.1)
        assert not mic.suppressing_local

    asyncio.run(go())


def test_pressing_again_cancels_the_tail():
    async def go():
        mic, got, _ = _attached()
        me = object()
        await mic.press(me)
        await mic.release(me)
        await mic.press(me)
        n = len(got)
        await asyncio.sleep(0.1)
        assert len(got) == n  # no silence while talking again

    asyncio.run(go())


def _run(check, **kw):
    async def go():
        server = CameraWebServer(FakeCamera(), fps=50, **kw)
        async with TestClient(TestServer(server.make_app())) as client:
            await check(client, server)

    asyncio.run(go())


def test_websocket_push_to_talk_round_trip():
    mic, got, _ = _attached()

    async def check(client, server):
        status = await (await client.get("/status.json")).json()
        assert status["push_to_talk"] is True
        ws = await client.ws_connect("/mic")
        await ws.send_str("hello 16000")
        await ws.send_str("down")
        await ws.send_bytes(np.full(320, 1000, np.int16).tobytes())
        for _ in range(50):
            if got:
                break
            await asyncio.sleep(0.01)
        assert got and np.frombuffer(got[0], np.int16)[0] == 1000
        await ws.send_str("up")
        await asyncio.sleep(0.05)
        assert not mic._held
        await ws.close()

    _run(check, remote_mic=mic)


def test_websocket_closed_mid_press_ends_the_turn():
    mic, _, _ = _attached()

    async def check(client, server):
        ws = await client.ws_connect("/mic")
        await ws.send_str("down")
        await asyncio.sleep(0.05)
        assert mic._held
        await ws.close()
        await asyncio.sleep(0.05)
        assert not mic._held

    _run(check, remote_mic=mic)


def test_websocket_refuses_foreign_pages_and_is_off_without_a_mic():
    mic, _, _ = _attached()

    async def check(client, server):
        r = await client.get("/mic", headers={"Origin": "https://evil.example"})
        assert r.status == 403

    _run(check, remote_mic=mic)

    async def check_off(client, server):
        assert (await client.get("/mic")).status == 404
        status = await (await client.get("/status.json")).json()
        assert status["push_to_talk"] is False

    _run(check_off)


def test_page_has_the_push_to_talk_button():
    async def check(client, server):
        html = await (await client.get("/")).text()
        assert 'id="ptt"' in html and "getUserMedia" in html and "echoCancellation" in html

    _run(check)


def test_tls_context_makes_a_self_signed_certificate_once(tmp_path):
    log = logging.getLogger("test")
    ctx = tls_context(tmp_path / "tls", log)
    assert isinstance(ctx, ssl.SSLContext)
    cert = tmp_path / "tls" / "cert.pem"
    made = cert.stat().st_mtime
    assert (tmp_path / "tls" / "key.pem").stat().st_mode & 0o077 == 0
    time.sleep(0.01)
    tls_context(tmp_path / "tls", log)
    assert cert.stat().st_mtime == made  # reused, not remade
