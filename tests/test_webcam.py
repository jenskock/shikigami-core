"""Camera web server: page, snapshot, MJPEG stream and status from the shared camera."""

import asyncio
import time

import cv2
import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from shikigami.app.webcam import CameraWebServer, JpegCache, draw_boxes
from shikigami.config import Config
from shikigami.hal.interfaces import Camera, Frame
from shikigami.perception.detectors import Detection


class FakeCamera(Camera):
    def __init__(self) -> None:
        self.frame: Frame | None = None

    def push(self, seq: int) -> None:
        img = np.full((480, 640, 3), seq * 10 % 255, dtype=np.uint8)
        self.frame = Frame(main=img, lores=img[::2, ::2], seq=seq, t=time.monotonic())

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def read_frame(self):
        return None if self.frame is None else self.frame.main

    def latest(self):
        return self.frame


def _face():
    return Detection(label="face", x=0.25, y=0.25, w=0.5, h=0.5, score=0.9)


def _run(cam, check, **kw):
    async def go():
        server = CameraWebServer(cam, fps=50, **kw)
        async with TestClient(TestServer(server.make_app())) as client:
            await check(client, server)

    asyncio.run(go())


def test_config_defaults_off_and_local():
    cfg = Config()
    assert cfg.webcam.enabled is False
    assert cfg.webcam.host == "127.0.0.1"


def test_draw_boxes_leaves_original_untouched():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    out = draw_boxes(img, [_face()])
    assert img.sum() == 0
    assert out[25, 50, 1] == 255  # green top edge of the box
    assert draw_boxes(img, None) is img


def test_jpeg_cache_encodes_once_per_frame():
    cam = FakeCamera()
    cam.push(1)
    cache = JpegCache(cam, lambda: None, max_side=320, quality=70)

    async def go():
        a = await cache.get(False)
        b = await cache.get(False)
        assert a is b and a[0] == 1
        cam.push(2)
        c = await cache.get(False)
        assert c[0] == 2
        img = cv2.imdecode(np.frombuffer(c[1], np.uint8), cv2.IMREAD_COLOR)
        assert max(img.shape[:2]) == 320

    asyncio.run(go())


def test_snapshot_503_without_frame_then_jpeg():
    cam = FakeCamera()

    async def check(client, _server):
        r = await client.get("/snapshot.jpg")
        assert r.status == 503
        cam.push(1)
        r = await client.get("/snapshot.jpg?boxes=0")
        assert r.status == 200
        assert r.headers["Content-Type"] == "image/jpeg"
        assert (await r.read())[:2] == b"\xff\xd8"

    _run(cam, check)


def test_index_and_status():
    cam = FakeCamera()
    cam.push(3)

    async def check(client, _server):
        r = await client.get("/")
        assert r.status == 200 and "stream.mjpg" in await r.text()
        s = await (await client.get("/status.json")).json()
        assert s["camera"] is True and s["seq"] == 3 and s["size"] == [640, 480]
        assert s["in_view"] == "one face"

    _run(cam, check, view=lambda: "one face")


def test_status_reports_battery_and_distance():
    from shikigami.hal.interfaces import SensorReading

    cam = FakeCamera()

    async def sensors():
        return SensorReading(distance_cm=37.84, battery_v=7.47, battery_pct=40)

    async def check(client, _server):
        s = await (await client.get("/status.json")).json()
        assert (s["battery_pct"], s["battery_v"], s["distance_cm"]) == (40, 7.47, 37.8)
        assert s["camera"] is False

    _run(cam, check, sensors=sensors)


def test_status_without_sensors_is_null():
    async def check(client, _server):
        s = await (await client.get("/status.json")).json()
        assert s["battery_pct"] is None and s["distance_cm"] is None
        assert s["ui"] == {}

    _run(FakeCamera(), check)


def test_status_includes_ui_rows_and_page_renders_them():
    cam = FakeCamera()
    ui = {
        "mood": "neutral",
        "face": "happy",
        "motion": "action: wave",
        "status": "speaking",
        "heard": "hi there",
        "latency": "ttfa=0.4s",
        "mic": "idle",
    }

    async def check(client, _server):
        s = await (await client.get("/status.json")).json()
        assert s["ui"] == ui
        body = await (await client.get("/")).text()
        for key, title in (
            ("mood", "Mood"),
            ("face", "Face"),
            ("motion", "Motion"),
            ("status", "Status"),
            ("heard", "Heard"),
            ("latency", "Latency"),
            ("mic", "Mic"),
        ):
            assert f'id="ui-{key}"' in body and f">{title}<" in body

    _run(cam, check, ui_state=lambda: ui)


def test_status_includes_the_inner_state_and_the_page_draws_its_bars():
    cam = FakeCamera()
    drives = {"valence": 0.2, "arousal": 0.5, "energy": 0.8, "social": 0.3, "boredom": 0.1}

    async def check(client, _server):
        s = await (await client.get("/status.json")).json()
        assert s["affect"] == drives
        body = await (await client.get("/")).text()
        for key, title in (
            ("energy", "Energy"),
            ("social", "Wants company"),
            ("boredom", "Bored"),
            ("happy", "Happy"),
            ("arousal", "Lively"),
        ):
            assert f'["{key}", "{title}"]' in body  # the page builds a bar per drive
        assert 'id="d-${k}"' in body

    _run(cam, check, affect=lambda: drives)


def test_status_without_an_inner_state_hides_the_bars():
    async def check(client, _server):
        assert (await (await client.get("/status.json")).json())["affect"] is None

    _run(FakeCamera(), check)


def test_stream_sends_new_frames_and_counts_clients():
    cam = FakeCamera()
    cam.push(1)

    async def check(client, server):
        r = await client.get("/stream.mjpg")
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        buf = b""
        while buf.count(b"--frame") < 1:
            buf += await r.content.readany()
        assert server.clients == 1
        cam.push(2)
        while buf.count(b"--frame") < 2:
            buf += await r.content.readany()
        assert buf.count(b"\xff\xd8") >= 2
        r.close()

    _run(cam, check, detections=lambda: [_face()])


def test_empty_host_listens_on_ipv4_and_ipv6():
    import socket

    import aiohttp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cam = FakeCamera()
    cam.push(1)

    async def go():
        server = CameraWebServer(cam, host="", port=port)
        await server.start()
        try:
            hosts = ["127.0.0.1"]
            if socket.has_ipv6:
                hosts.append("[::1]")
            async with aiohttp.ClientSession() as http:
                for h in hosts:
                    async with http.get(f"http://{h}:{port}/status.json") as r:
                        assert r.status == 200, h
        finally:
            await server.stop()

    asyncio.run(go())


def test_sleep_button_only_with_handler_and_header():
    cam = FakeCamera()
    calls: list[int] = []

    async def without(client, _server):
        assert (await (await client.get("/status.json")).json())["can_sleep"] is False
        assert (await client.post("/sleep", headers={"X-Kogane": "sleep"})).status == 404

    async def with_handler(client, _server):
        assert (await (await client.get("/status.json")).json())["can_sleep"] is True
        assert (await client.get("/sleep")).status == 405  # never on a plain GET
        assert (await client.post("/sleep")).status == 403  # header guards against CSRF
        assert calls == []
        assert (await client.post("/sleep", headers={"X-Kogane": "sleep"})).status == 200
        assert calls == [1]

    _run(cam, without)
    _run(cam, with_handler, on_sleep=lambda: calls.append(1))
