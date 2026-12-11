"""Abstract hardware interfaces (HAL).

The core only ever talks to these interfaces. Vendor libraries (SunFounder
`pidog` / `picrawler` / `robot_hat` / `vilib`) may only be imported inside the
matching backend module — never here, never in the core.
"""

from __future__ import annotations

import abc
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SensorReading:
    distance_cm: float | None = None
    touch: bool = False
    imu: dict[str, float] = field(default_factory=dict)
    sound_direction_deg: float | None = None
    battery_v: float | None = None  # None = this body cannot measure it
    battery_pct: int | None = None


class Motion(abc.ABC):
    @property
    def moving(self) -> bool:
        return False

    @property
    def heading(self) -> str | None:
        """Where the body is going: forward | backward | turn, or None.

        Backends that do not know report ``"forward"`` while moving, so the obstacle
        stop stays on for them.
        """
        return "forward" if self.moving else None

    @abc.abstractmethod
    async def walk(
        self, direction: str = "forward", speed: float = 0.5, duration_s: float | None = None
    ) -> None: ...

    @abc.abstractmethod
    async def turn(
        self,
        direction: str = "left",
        angle_deg: float | None = None,
        speed: float = 0.5,
        duration_s: float | None = None,
    ) -> None: ...

    @abc.abstractmethod
    async def sit(self) -> None: ...

    @abc.abstractmethod
    async def stand(self) -> None: ...

    @abc.abstractmethod
    async def lie(self) -> None: ...

    async def rest(self) -> None:
        """Power-off pose: servos to the rest pose, limp where the hardware allows. Default: lie."""
        await self.lie()

    def wake(self) -> None:
        """Undo rest() when the power-off did not happen. Default no-op."""
        return

    @abc.abstractmethod
    async def wag(self, duration_s: float | None = None) -> None: ...

    @abc.abstractmethod
    async def look_at(self, x: float, y: float) -> None: ...  # normalized -1.0 .. 1.0

    @abc.abstractmethod
    async def stop(self) -> None: ...

    @abc.abstractmethod
    async def play_action(self, name: str) -> None: ...

    def set_phase(self, phase: str) -> None:
        """Conversation phase (idle | listening | thinking | speaking) for the body's
        posture. Default: no-op (bodies without a continuous controller)."""
        return

    def set_tone(self, z: float, pitch: float, breath_rate: float, depth: float) -> None:
        """The mood's share of posture (mm, deg) and breathing (factors). Default: no-op."""
        return

    def set_speech_level(self, level: Callable[[], float] | None) -> None:
        """Source of the robot's own voice loudness (0..1) for speech motion. Default: no-op."""
        return

    def glance(self, yaw: float, pitch: float, hold_s: float = 1.5) -> bool:
        """Look somewhere on purpose (deg: yaw > 0 left, pitch > 0 up), ahead of face
        tracking for ``hold_s``. False = not available now. Default: not available."""
        return False

    def gesture(self, name: str, intensity: float = 1.0) -> bool:
        """A short procedural body gesture (nod, tilt, perk, ...) on top of whatever the
        body does. False = not available now (no controller, not standing, unknown)."""
        return False


@dataclass(frozen=True)
class Frame:
    """One camera frame in both streams. Same shapes on Pi and Mac (see CameraConfig).

    ``main`` and ``lores`` are BGR uint8 ndarrays: ``main`` is the full frame for
    snapshots, ``lores`` the small frame detectors run on. ``seq`` increases by one
    per delivered frame; ``t`` is ``time.monotonic()`` at capture.
    """

    main: Any
    lores: Any
    seq: int
    t: float


class Camera(abc.ABC):
    @abc.abstractmethod
    async def start(self) -> None: ...

    @abc.abstractmethod
    async def read_frame(self) -> Any | None: ...  # latest main frame (BGR ndarray)

    def latest(self) -> Frame | None:
        """Newest frame without blocking, or None. Cameras without streams return None."""
        return None

    async def snapshot_jpeg(self, max_side: int = 768, quality: int = 80) -> bytes | None:
        """JPEG of the newest main frame, longest side <= max_side. None without a frame."""
        return None

    async def preview_frame(self, detections: list | None = None) -> None:
        """Show the latest frame with detection boxes, if there is a preview. No-op default."""
        return None

    @abc.abstractmethod
    async def stop(self) -> None: ...


class Audio(abc.ABC):
    @abc.abstractmethod
    async def record(self, max_s: float = 8.0, silence_s: float = 1.2) -> bytes:
        """Legacy capture hook. The Pipecat transport owns the mic and this returns empty WAV."""
        ...

    @abc.abstractmethod
    async def play(self, data: bytes, fmt: str = "wav") -> None: ...

    def set_muted(self, muted: bool) -> None:
        """Optional: abort in-flight record when muted. Default no-op."""
        _ = muted


class Sensors(abc.ABC):
    @abc.abstractmethod
    async def read(self) -> SensorReading: ...


class Expression(abc.ABC):
    """Face / LEDs / expressive sounds."""

    @abc.abstractmethod
    async def start(self) -> None: ...

    @abc.abstractmethod
    async def update(self, dt_s: float) -> None: ...

    @abc.abstractmethod
    async def emote(self, name: str) -> None: ...

    @abc.abstractmethod
    async def set_mood(self, mood: str) -> None: ...

    @abc.abstractmethod
    async def speak_visual(self, active: bool) -> None: ...

    async def look_at(self, x: float, y: float) -> None:
        """Point the eyes at image position (x right, y up, -1..1). Default: no-op."""
        return None

    def set_tired(self, amount: float) -> None:
        """Heavy eyelids from the mood, under any face (0 awake .. 1). Default: no-op."""
        return

    @abc.abstractmethod
    async def stop(self) -> None: ...

    @property
    def current_emotion(self) -> str:
        """Emotion currently shown, for status displays (web page, logs)."""
        return "neutral"


@dataclass
class HAL:
    """A complete hardware abstraction: one instance per backend."""

    backend: str
    motion: Motion
    camera: Camera
    audio: Audio
    sensors: Sensors
    expression: Expression

    async def start(self) -> None:
        await self.expression.start()
        try:
            await self.camera.start()
        except Exception as exc:
            logging.getLogger("shikigami.hal").warning("camera unavailable: %s", exc)

    async def stop(self) -> None:
        await self.camera.stop()
        await self.expression.stop()
