"""Shared mutable sim state — shown in the window and readable by the app."""

from __future__ import annotations

_TOOL_LOG_MAX = 200


class SimState:
    def __init__(self, backend: str = "sim") -> None:
        self.backend = backend
        self.last_motion: str = ""
        self.mood: str = "neutral"
        self.activity: str = ""  # what it does on its own (brain/behaviour.py)
        # inner state 0..1 (valence -1..1): energy, social, boredom, valence, arousal
        self.affect: dict[str, float] | None = None
        self.last_heard: str = ""
        self.last_latency: str = ""
        self.status: str = "idle"
        self.mic: str = ""
        self.mic_level: float = 0.0
        self.mic_muted: bool = False
        self.gaze_x: float = 0.0
        self.gaze_y: float = 0.0
        self.servo_angles: list[float] = []
        self.servo_labels: list[str] = []
        self.leg_coords: list[list[float]] = []
        # World pose on the floor (mm / deg)
        self.body_x: float = 0.0
        self.body_y: float = 0.0
        self.body_yaw_deg: float = 0.0
        # Replaced whole per pose so the view never mixes two frames.
        self.body_pose: object | None = None
        self.playback_speed: float = 1.0
        self.tool_log: list[str] = []

    def append_tool(self, line: str) -> None:
        text = line.strip()
        if not text:
            return
        self.tool_log.append(text)
        if len(self.tool_log) > _TOOL_LOG_MAX:
            del self.tool_log[: len(self.tool_log) - _TOOL_LOG_MAX]
