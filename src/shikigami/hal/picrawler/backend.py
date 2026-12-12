"""PiCrawler backend (SunFounder spider).

On a Raspberry Pi with SunFounder libs installed, uses the real ``picrawler``
package. On Mac / missing libs, falls back to ``SoftPicrawler`` plus the sim
camera/audio/expression/dashboard so development stays device-faithful.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from shikigami.expression.eyes.state import EyesConfig

from ..cameras import make_camera
from ..errors import BackendUnavailable
from ..interfaces import HAL, Camera, Expression, SensorReading, Sensors
from ..sim.audio import SimAudio
from ..sim.dashboard import SimDashboard
from ..sim.expression import SimExpression
from ..sim.sensors import SimSensors
from ..sim.state import SimState
from . import gaits
from .battery import BatteryMonitor, robot_hat_volts
from .body import BodySettings
from .i2c_bus import BusArbiter
from .motion import PicrawlerMotion
from .oled import OledExpression, Sh1106, open_i2c
from .power import PowerGuard, pi_undervoltage
from .soft import SoftPicrawler, limit_coxa
from .ultrasonic import UltrasonicReader, robot_hat_reader

try:
    from picrawler import Picrawler  # type: ignore

    _HAS_PICRAWLER = True
except ImportError:  # pragma: no cover - depends on host
    Picrawler = None  # type: ignore[assignment]
    _HAS_PICRAWLER = False

INSTALL_HINT = (
    "picrawler backend requires the SunFounder libs on the Pi: "
    "uv pip install 'robot-hat @ git+https://github.com/sunfounder/robot-hat.git@v2.0' "
    "'picrawler @ git+https://github.com/sunfounder/picrawler.git' pyaudio "
    "(neither is on PyPI in a compatible combo; picrawler needs robot_hat's Robot class "
    "and utils.reset_mcu, which only the robot-hat v2.0 branch has)"
)

ROBOT_HAT_BUS = 1  # robot_hat's I2C bus (servos, ADC)

# BCM pins; adjust for your wiring
DEFAULT_PINS = SoftPicrawler.PIN_LIST
_REST_ON_STOP_S = 20.0  # systemd waits 90 s before it kills the service


def _open_picrawler() -> Any:  # pragma: no cover - Pi hardware
    """SunFounder's Picrawler without its start-up snap.

    ``robot_hat.Robot.__init__`` drives every servo to 0° at full speed, one after the
    other; from the floor that jerks the body up. With an empty ``init_order`` no servo
    is written: they stay limp until the first (interpolated) move.
    """
    if Picrawler is None:
        raise ImportError("picrawler")
    from robot_hat import Robot  # type: ignore

    class _NoSnapRobot(Robot):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["init_order"] = []
            super().__init__(*args, **kwargs)

    class _Crawler(Picrawler, _NoSnapRobot):  # MRO: Picrawler -> _NoSnapRobot -> Robot
        pass

    return _Crawler(DEFAULT_PINS)


class PicrawlerExpression(Expression):
    def __init__(self, log: logging.Logger, inner: Expression | None = None) -> None:
        self._log = log
        self._inner = inner
        self._emotion = "neutral"

    async def start(self) -> None:
        if self._inner is not None:
            await self._inner.start()

    async def update(self, dt_s: float) -> None:
        if self._inner is not None:
            await self._inner.update(dt_s)

    async def emote(self, name: str) -> None:
        self._log.info("[picrawler] emote %s", name)
        self._emotion = name.lower().strip()
        if self._inner is not None:
            await self._inner.emote(name)

    async def set_mood(self, mood: str) -> None:
        self._log.info("[picrawler] mood=%s", mood)
        if self._inner is not None:
            await self._inner.set_mood(mood)

    async def speak_visual(self, active: bool) -> None:
        if self._inner is not None:
            await self._inner.speak_visual(active)

    async def look_at(self, x: float, y: float) -> None:
        if self._inner is not None:
            await self._inner.look_at(x, y)

    def set_tired(self, amount: float) -> None:
        if self._inner is not None:
            self._inner.set_tired(amount)

    async def stop(self) -> None:
        if self._inner is not None:
            await self._inner.stop()

    @property
    def current_emotion(self) -> str:
        if self._inner is not None:
            return self._inner.current_emotion
        return self._emotion


class PicrawlerSensors(Sensors):
    def __init__(
        self,
        inner: Sensors | None = None,
        ultrasonic: UltrasonicReader | None = None,
        battery: BatteryMonitor | None = None,
    ) -> None:
        self._inner = inner
        self.ultrasonic = ultrasonic
        self.battery = battery

    async def read(self) -> SensorReading:
        if self._inner is not None:
            return await self._inner.read()
        reading = SensorReading()
        if self.ultrasonic is not None:
            reading.distance_cm = self.ultrasonic.distance_cm()
        if self.battery is not None:
            reading.battery_v = self.battery.volts
            reading.battery_pct = self.battery.percent
        return reading


def body_settings(cfg, *, camera_on_body: bool) -> BodySettings | None:
    """The ``body:`` config as controller settings; None = off (V1 behaviour)."""
    b = cfg.body
    if not b.enabled:
        return None
    return BodySettings(
        hz=b.hz,
        breath_mm=b.breath_mm,
        breaths_per_min=b.breaths_per_min,
        gaze_yaw_deg=b.gaze_yaw_deg,
        gaze_pitch_deg=b.gaze_pitch_deg,
        camera_on_body=camera_on_body,
        camera_hfov_deg=b.camera_hfov_deg,
        camera_vfov_deg=b.camera_vfov_deg,
        gain=b.gain,
        hold_s=b.hold_s,
        omega=b.omega,
        conversation=b.conversation,
    )


def _make_battery(  # pragma: no cover - Pi
    log: logging.Logger, bus: BusArbiter
) -> BatteryMonitor | None:
    try:
        read_volts = robot_hat_volts()
    except Exception as exc:
        log.warning("battery reading off: %s", exc)
        return None
    # two transactions: nothing may come in between (garbage volts otherwise)
    return BatteryMonitor(bus.urgent_fn(read_volts), log=logging.getLogger("shikigami.battery"))


def _make_power_guard(
    cfg, battery: BatteryMonitor | None, log: logging.Logger
) -> PowerGuard | None:  # pragma: no cover - Pi
    pcfg = cfg.power
    if not pcfg.guard:
        return None
    undervolt = pi_undervoltage()
    if undervolt is None:
        log.warning("power guard: no under-voltage sensor found; battery checks only")
    return PowerGuard(
        undervolt,
        battery,
        min_move_v=pcfg.min_move_v,
        critical_v=pcfg.critical_v,
        dip_hold_s=pcfg.dip_hold_s,
        log=logging.getLogger("shikigami.power"),
    )


def _make_ultrasonic(cfg, log: logging.Logger) -> UltrasonicReader | None:  # pragma: no cover
    ucfg = cfg.ultrasonic
    if not ucfg.enabled:
        return None
    try:
        read_cm = robot_hat_reader(ucfg.trig, ucfg.echo)
    except Exception as exc:
        log.warning("ultrasonic off (%s/%s): %s", ucfg.trig, ucfg.echo, exc)
        return None
    log.info("ultrasonic: trig=%s echo=%s @ %.0f Hz", ucfg.trig, ucfg.echo, ucfg.hz)
    return UltrasonicReader(
        read_cm, hz=ucfg.hz, max_cm=ucfg.max_cm, log=logging.getLogger("shikigami.ultrasonic")
    )


def _make_oled(cfg, log: logging.Logger, bus: BusArbiter) -> Expression | None:  # pragma: no cover
    ocfg = cfg.oled
    if not ocfg.enabled:
        return None
    try:
        write, close = open_i2c(ocfg.bus, ocfg.address)
    except OSError as exc:
        log.warning("oled off (i2c-%s @ 0x%02x): %s", ocfg.bus, ocfg.address, exc)
        return None
    if ocfg.bus == ROBOT_HAT_BUS:
        write = bus.idle_fn(write)  # shares the bus with the servos: fill the gaps only
    eyes_cfg = EyesConfig.from_mapping(cfg.eyes.model_dump()).apply_personality()
    log.info("oled: SH1106 on i2c-%s @ 0x%02x", ocfg.bus, ocfg.address)
    return OledExpression(
        Sh1106(write, rotate_180=ocfg.rotate_180, contrast=ocfg.contrast),
        eyes_cfg=eyes_cfg,
        eye_size=ocfg.eye_size,
        threshold=ocfg.threshold,
        log=logging.getLogger("shikigami.oled"),
        close=close,
    )


class PicrawlerHAL(HAL):
    """Real Picrawler on Pi; SoftPicrawler + sim chrome when libs are missing."""

    _stand_on_start = False
    _rest_on_stop = False
    _sensor_readers: list[UltrasonicReader | BatteryMonitor | PowerGuard] = []
    power: PowerGuard | None = None
    _body_motion: PicrawlerMotion | None = None  # runs the body thread (V2 body controller)

    def __init__(self, cfg) -> None:
        log = logging.getLogger("shikigami.picrawler")
        soft = not _HAS_PICRAWLER
        if soft:
            log.info("SunFounder picrawler not installed — using SoftPicrawler")
            crawler: Any = SoftPicrawler(DEFAULT_PINS, realtime=True)
            limit_coxa(crawler, cfg.body.coxa_inward_limit_deg)
            crawler.display_hz = 30.0
            eyes_cfg = EyesConfig.from_mapping(cfg.eyes.model_dump()).apply_personality()
            self.state = SimState(backend="picrawler")
            dashboard = SimDashboard(enabled=cfg.sim.window or cfg.sim.camera_preview, log=log)
            dashboard.state = self.state
            self.dashboard = dashboard
            camera: Camera = make_camera(cfg, on_robot=False, dashboard=dashboard, log=log)
            audio = SimAudio.from_sim_config(
                cfg.sim,
                log=log,
                on_level=lambda n: setattr(self.state, "mic_level", n),
            )
            sensors: Sensors = SimSensors(
                touch_prob=cfg.sim.fake_touch_prob, sound_prob=cfg.sim.fake_sound_prob
            )
            expression: Expression = SimExpression(
                cfg.sim.window, self.state, dashboard, log, eyes_cfg=eyes_cfg
            )
            # the Mac webcam does not turn with the soft body
            motion = PicrawlerMotion(
                crawler,
                log,
                state=self.state,
                rest_height_mm=cfg.power.rest_height_mm,
                body=body_settings(cfg, camera_on_body=False),
            )
            self._body_motion = motion
            crawler.get_playback_speed = lambda: float(self.state.playback_speed)
            crawler.realtime = False
            crawler.do_step(gaits.x_frame(), 80)
            motion._publish("stand")
            crawler.realtime = True
            super().__init__(
                backend="picrawler",
                motion=motion,
                camera=camera,
                audio=audio,
                sensors=sensors,
                expression=expression,
            )
            return

        try:
            crawler = _open_picrawler()
        except Exception as exc:  # pragma: no cover - Pi hardware
            raise BackendUnavailable(f"{INSTALL_HINT} ({exc})") from exc
        limit_coxa(crawler, cfg.body.coxa_inward_limit_deg)  # keeps the rear leg off the mic arm

        # one owner for bus 1: servo frames and battery reads whole, the OLED in the gaps
        bus = BusArbiter()
        bus.guard_crawler(crawler)
        self.state = None
        self.dashboard = None
        sensors = PicrawlerSensors(
            ultrasonic=_make_ultrasonic(cfg, log), battery=_make_battery(log, bus)
        )
        self.power = _make_power_guard(cfg, sensors.battery, log)
        motion = PicrawlerMotion(
            crawler,
            log,
            state=None,
            rest_height_mm=cfg.power.rest_height_mm,
            power=self.power,
            body=body_settings(cfg, camera_on_body=True),
        )
        motion.assume_rest_pose()  # where stop() left the body; stand() rises from there
        self._body_motion = motion
        self._rest_on_stop = True
        super().__init__(
            backend="picrawler",
            motion=motion,
            camera=make_camera(cfg, on_robot=True, log=log),
            audio=SimAudio.from_sim_config(cfg.sim, log=log),
            sensors=sensors,
            expression=PicrawlerExpression(log, inner=_make_oled(cfg, log, bus)),
        )
        self._sensor_readers = [
            r for r in (sensors.ultrasonic, sensors.battery, self.power) if r is not None
        ]
        # The servos start limp in the rest pose; stand up from there.
        self._stand_on_start = True
        self._log = log

    async def start(self) -> None:
        await super().start()
        for reader in self._sensor_readers:
            reader.start()
        if self._stand_on_start:
            try:
                await self.motion.stand()
            except Exception as exc:  # pragma: no cover - Pi hardware
                self._log.warning("could not stand up after start: %s", exc)
        if self._body_motion is not None:
            self._body_motion.start_body()  # after standing: the body moves only from the X

    async def stop(self) -> None:
        motion = self._body_motion
        if self._rest_on_stop and motion is not None and not motion.resting:
            # Lower the body slowly before the servos let go; otherwise it stays up
            # until the next start resets the servo board, and then drops.
            try:
                await asyncio.wait_for(motion.rest(), _REST_ON_STOP_S)
            except Exception as exc:  # pragma: no cover - Pi hardware
                self._log.warning("could not rest before stopping: %s", exc)
        if motion is not None:
            motion.stop_body()
        for reader in self._sensor_readers:
            await asyncio.to_thread(reader.stop)
        await super().stop()
