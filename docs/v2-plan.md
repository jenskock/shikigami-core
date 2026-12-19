# V2 plan: from reactive to present

V1 works: it hears, sees, answers, walks and remembers. But it only *reacts*. V2 is about
making Kogane feel alive in the room, the way Reachy Mini (Pollen Robotics) and the
BD-X-style duck robots (Disney's bipedal droid and its open-source followers) do.

Constraints agreed with the owner:

- Hardware additions are welcome.
- Kogane lives on the floor, so it can walk around on its own.
- Sounds without words (chirps, trills) are wanted.
- Servo noise is not a design constraint. If it gets annoying, the robot gets switched off.

## Current status (2026-12-11, break)

**Software: fine for now.** Phases 0–3 and 5 are built and run on the robot; phase 4
waits for hardware. Phase 5 (behaviour selector) is built but not yet committed or
watched on the robot (`make voice-lines` for the new "waking" lines first).

**Shell (printed test fit): fine in general, but**

- the holes don't fit (positions/sizes have to be measured again on the real parts);
- there is **no opening for the on/off switch**: forgotten, must go in.

**Microphone: the weakest part right now.** Kogane barely understands what is said.
Most likely the servo noise of the continuous motion (breathing, gaze, nods) reaches
the small USB mic, which sits right next to the servos and the body. Plan:

- a new, better mic, most likely a **mic array with echo cancellation and sound
  direction** (H2: ReSpeaker 4-mic / XVF3800). It also allows interrupting Kogane while
  it talks and turning towards whoever speaks;
- mounted **on top of the shell**, away from the leg servos and the speaker;
- shell v8 gets the mount, together with the fixed holes and the switch opening (and
  later the touch pads and the IMU of phase 4, and possibly a tilted camera);
- until then, worth trying: less motion while listening (the listening posture already
  holds the breathing; gaze and nods could pause too) and checking `sim.mic_gain`.

Next after the break: measure the shell's holes and the switch, pick the mic, shell v8.

## Why V1 feels reactive

1. **The body is still between commands.** Every move is a keyframe clip behind a lock
   (`hal/picrawler/motion.py` `_run`) that returns to the X stance. While idle, only the
   eyes move.
2. **Gaze lives only in the eyes.** The body turns only after a face stays off-centre for
   1.2 s (`_FOLLOW_DWELL_S`). It then snaps into a fixed `look left/right` pose and snaps
   back 2 s later. Reachy follows you continuously and smoothly, and that is most of why
   it feels present.
3. **It has no inner life.** Everything starts from an event (a face, speech, an LLM
   answer). The only thing it does on its own is greetings with cooldowns
   (`brain/attention.py`). Mood is one string in the key-value store. Nothing builds up
   over time, so nothing happens unless something triggers it.
4. **Conversation has no body.** No listening posture, no looking away while thinking,
   no motion driven by its own speech, no nods while you talk. `speak_visual` is just a
   boolean.
5. **The only voice is the LLM, at 1–2 s.** BD-X-style robots respond within about
   100 ms with a body cue or a chirp. Words can come later.

## Principles

- **Never fully still.** One control loop adds up layers: a primary move plus offsets for
  breathing, gaze and speech wobble.
- **Local reaction within 200 ms.** Words can follow later.
- **Internal drives** make things happen when nobody is interacting.
- **The LLM sets intent and words.** It never drives the body directly.

Key insight for the PiCrawler: with the feet planted, the body works like a 6-axis head,
similar to Reachy's platform. `gaits.frame(feet, Pose(...))` and the IK in
`kinematics.py` can already do this. V1 uses it only for a few fixed poses.

Being on the floor, Kogane is much smaller than the people around it. Looking up at faces
is its default posture, so the pitch range (`LOOK_PITCH_MM`) has to grow.

## Hardware additions (in order of impact)

| # | Addition | Why | Effort |
|---|---|---|---|
| H1 | **Separate 5 V supply for the Pi** (its own buck converter from the battery, no longer shared with the servos) | Removes the cause of the brownouts. Continuous motion and wandering depend on it | Low |
| H2 | **USB mic array with echo cancellation and sound direction** (ReSpeaker 4-mic / XVF3800) | Turns towards whoever speaks. Hardware echo cancellation lets you interrupt it while it talks and replaces the echo guard | Low |
| H3 | **IMU** (BNO085, I2C) | Notices being picked up, tilted, bumped or tipped over. Also stabilises walking | Low |
| H4 | **Capacitive touch** (MPR121, copper tape inside the shell: head, back, sides) | Petting, with reactions per zone and a bond that grows over time | Low–medium |
| H5 | **Downward distance sensors (cliff)** at the front plus an **8×8 multizone distance sensor** at the front (VL53L5CX) | Safe floor exploration that avoids stairs and obstacles. Much better than the single ultrasonic sensor | Medium |
| H6 | **More compute for vision:** Pi 5 + AI HAT (Hailo), or the Pi AI Camera (IMX500), or streaming detection to jesktop | Object detection is off today because it halved walking speed on the Pi 4. Watching people, pets and motion all the time needs it. Preferred: Pi 5 + Hailo | Medium |
| H7 | **Better speaker** with a small resonance chamber in the shell | Sounds and voice carry more personality | Low |
| H8 | **Charging dock** (contacts under the body, an ArUco/AprilTag marker on the dock) | Goes to bed on its own when the battery is low or it is late. A daily routine | High, last |

**The shell isn't printed yet, so it becomes v8 before printing.** It adds a mic array on
top, touch pad pockets, cliff sensor windows at the front underside, a multizone sensor
window in the mouth grille, a speaker chamber, and an IMU mount near the middle of the
body. See `shell/README.md`.

## Software architecture

### A. BodyController (core)

- A 50 Hz loop with one target: body pose (x, y, z, roll, pitch, yaw) with the feet
  planted, solved by IK and written straight to the servos.
- It skips `do_step`'s keyframe interpolation. Each joint gets limits on speed and
  acceleration through damped springs (reuse `expression/eyes/spring.py`).
- A deadband stops the servos from hunting back and forth.
- Walk, turn, dance and rest become **exclusive clips**: they take over the body and hand
  control back when done.
- The PowerGuard keeps working: a trip freezes the layers and puts the feet down.

### B. Motion layers (additive, weighted, blended)

- **Posture** from inner state: low and tucked when sleepy or sad, tall when alert.
- **Breathing**: a slow change in height and pitch, with amplitude set by arousal.
- **Gaze**: the eyes lead (fast, with saccades) and the body follows with lag. Targets
  come from faces, bodies and the mic array's sound direction. This replaces the
  dwell-and-snap follow.
- **Speech wobble** driven by the TTS audio envelope.
- **Procedural gestures**: nod, tilt ("huh?"), shake, perk up, flinch, shiver.
- **Fidgets**: shifting weight, re-placing a leg, a small foot tap.

### C. Inner state (`brain/affect.py`)

- Valence and arousal.
- Drives:
  - **energy**, from battery and time of day
  - **social need**, rises when alone
  - **boredom/curiosity**, rises when nothing new happens
  - **bond** per person, from touch, conversation and time spent together
- Saved across restarts, decays over time.
- Feeds posture, eye settings (blink rate, eyelids), sound colour, behaviour selection
  and the LLM prompt.

### D. Behaviour selector (about 2 Hz, utility-based)

Activities:

- **Engaged**: in a conversation.
- **Watching**: someone or something is in view.
- **Looking around**: nothing in view.
- **Exploring/Wandering**: walks the room.
- **Following**: walks after a person or the cat.
- **Seeking attention**: social need is high.
- **Dozing**: energy is low.
- **Going home**: walks to the dock (H8).

A salience ranking decides what to look at: face > voice onset > motion > objects >
random points of interest. Novelty and boredom keep it from staring at one thing
forever. With several people present, it switches gaze between them.

### E. Body-aware locomotion

- Walks while gaze tracking keeps running.
- Cliff and obstacle reflexes (H5) stop it and make it back off. They run in the reflex
  loop and never wait for the network.
- A rough room memory from odometry and the IMU: places it has visited, favourite spots,
  "the cat is often here".

### F. Embodied conversation (hooks on Pipecat frames)

- **You start speaking**: turns to the sound direction, holds still, perks up.
- **LLM thinking**: looks away, tilts slightly.
- **It speaks**: holds your face, speech wobble.
- **You talk for a while**: nods now and then.

It holds still while listening, so servo hum can't make the voice detector think someone
is speaking. That also reads as attentive.

### G. Sound vocabulary

- A small set of procedurally synthesised sounds: chirps, trills, "hm?", yawn, purr,
  startle. Each is built from pitch and envelope settings, in the spirit of BD-X.
- The current emotion sets their colour.
- Mixed into the audio output alongside TTS. Triggered locally, never by the LLM.
- With the mic array's echo cancellation they don't block listening. Until then they go
  through the echo guard.

### H. LLM

- A `gesture(name, intensity)` tool.
- Inner state and recent experiences go into the prompt ("was petted 3×", "explored the
  hallway", "the cat was there").
- Proactive speech can also start from drives (e.g. high social need), not only from
  someone arriving. The current rate limits in `attention.py` stay.

## Phases

| # | Phase | Hardware | Done when |
|---|---|---|---|
| 0 | Power fix plus a spike on the real robot: servo write rate over I2C, steady current draw | H1 | 30 min of continuous micro-motion without an under-voltage warning |
| 1 | BodyController, breathing, continuous gaze (sim first, using the body view) | – | Never fully still; smooth tracking |
| 2 | Embodied conversation, gestures, sound vocabulary | H2, H7 | Reaction within 200 ms after you start speaking; turns towards who is talking; you can interrupt it while it talks |
| 3 | Inner state wired to posture, eyes and sounds | – | Moods are visible in its body |
| 4 | Touch and IMU reactions (pet, pick up, bump), bond per person | H3, H4 | Distinct reactions; the bond affects greetings |
| 5 | Behaviour selector and idle behaviours | – | 30 min alone shows several distinct behaviours |
| 6 | Wandering, following, cliff/obstacle safety, room memory | H5, H6 | Wanders the living room for 1 h without getting stuck or falling |
| 7 | LLM tools and prompt, drive-based proactive speech | – | Proactive lines come from drives, still rate-limited |
| 8 | Charging dock, going to bed on its own | H8 | Docks without help when the battery is low |
| ∥ | Shell v8, in parallel with phases 0–2 | all mounts | Printed and fitted |

Start phases 0 and 1 together: the BodyController can be built fully in the sim while the
power fix and the hardware orders are underway.

### Phase 0: running the spike

`scripts/body_spike.py` puts the V2 load on the robot: the body breathes, sways, tilts
and glances over planted feet, a new pose per tick written straight to all 12 servos
(`gaits.body_frame`, profiles in `hal/picrawler/spike.py`). It records loop timing,
servo write time, battery voltage and the Pi's under-voltage flag, stops on a dip, and
lies down at the end. The Robot HAT has no current sensor, so current shows up only as
battery sag (moving vs. holding still).

30 min sweep (calm, lively, max), then a run with OLED bus load, then a Mac dry run:

```bash
make deploy
make body-spike
make body-spike SPIKE_ARGS="--minutes 5 --profile lively --oled"
uv run python scripts/body_spike.py --soft --fast --minutes 3
```

The summary at the end says whether 50 Hz holds, how long a servo write takes (with and
without `--oled`), how far the battery sags per profile, and whether the Pi saw
under-voltage.

### Phase 0 results

**Run 1, 2026-12-10**: 30 min sweep, today's power (no H1), battery 8.02 V at start,
I2C at 100 kHz, OLED idle.

| Profile | Rate | Loop p95 / max | Servo write p50 / p95 | Battery median | Sag vs. still | Under-voltage |
|---|---|---|---|---|---|---|
| calm | 50.0 Hz | 20.0 / 37.2 ms | 11.9 / 13.5 ms | 8.00 V | 0.05 V | none |
| lively | 50.0 Hz | 20.0 / 26.0 ms | 11.9 / 13.5 ms | 7.95 V | 0.10 V | none |
| max | 50.0 Hz | 20.0 / 21.7 ms | 11.9 / 13.5 ms | 7.89 V | 0.16 V | none |

`get_throttled` was 0x0 before and after. The pass criterion was met on a full battery:
30 min of continuous motion without an under-voltage warning.

What it means:

- **Power is fine on a full battery.** Continuous small motion barely draws current
  (0.16 V sag at most). The brownouts came from big, fast moves on a weak battery, not
  from this kind of motion. H1 stays on the list for wandering and the dance, but it no
  longer blocks phase 1.
- **The I2C bus is the real limit.** One write of all 12 servos takes about 12 ms at
  100 kHz, so 50 Hz uses 60 % of the loop and the bus tops out near 80 Hz. The OLED
  shares the bus (about 90 ms for a full frame at 100 kHz). For the BodyController:
  - writes run in their own thread, never in the control loop;
  - a deadband: servos whose angle didn't change are not written;
  - try the bus at 400 kHz (`dtparam=i2c_arm_baudrate=400000`), if the Robot HAT's MCU
    keeps up.
- **The reachable range is not convex.** The old `max` profile passed every corner
  check and still clamped the front femur for 6 s out of 10 min (body high, front up,
  shifted forward, rolled). The profile was reduced and the tests now sample the whole
  range and replay 10 min of motion. The BodyController must check every pose against
  the IK and pull it back towards neutral when it doesn't fit.
- **The battery minimum was exactly 7.43 V in all three segments**, even though the
  medians differ. That looks like occasional bad ADC reads rather than real dips;
  the CSV shows when they happened. It doesn't change the result: the Pi never
  reported under-voltage.

**Runs 2–5, 2026-12-10**: 2 min each, `lively`, before and after
`dtparam=i2c_arm_baudrate=400000` in `/boot/firmware/config.txt`.

| Bus | OLED load | Rate | Write all 12 servos, motion p50 | Bench p50 | Battery read p95 | Battery during motion |
|---|---|---|---|---|---|---|
| 100 kHz | off | 50.0 Hz | 11.9 ms | 5.2–10.7 ms | 4.5 ms | 7.89 V (min 7.43) |
| 100 kHz | full frames | 5.1 Hz | 198 ms | 79 ms | 65 ms | 7.93 V |
| 400 kHz | off | 50.0 Hz | 4.05 ms | 1.7 ms | 1.3 ms | 7.92 V (min 7.43) |
| 400 kHz | full frames | 22.4 Hz | 43.9 ms | 44.5 ms | 13.7 ms | **no valid read** |

The Robot HAT and the OLED work at 400 kHz (the service ran normally with it). No
under-voltage in any run.

What it means:

- **400 kHz stays.** Servo writes are about 3× faster; without the OLED, 50 Hz uses 20 %
  of the loop.
- **The OLED still blocks the servos.** Every one of the 12 servo writes is its own I2C
  transaction and waits behind an OLED page (about 130 bytes). With the OLED sending
  without pause, 12 servos take 44 ms. The `--oled` load is the worst case (17 full
  frames a second); the real eyes send only changed pages, but every blink changes
  several.
- **Reads get corrupted when threads share the bus.** A battery read is two transactions
  (write the register, read the value). A servo write from another thread in between
  returns garbage. With OLED load not one battery read during motion was valid, and the
  minimum of exactly 7.43 V in every run without OLED is most likely the same garbage
  landing in the plausible range. V1 has the same race: `BatteryMonitor` reads in its
  own thread while gestures write servos.

Consequence for phase 1: **one owner for I2C bus 1.** A single bus thread runs every
transaction, in a fixed order per tick:

1. the 12 servo writes (about 4 ms);
2. the battery read (every few ticks), whole, nothing in between;
3. OLED pages in the time that is left (about 14 ms per 20 ms tick, so roughly
   4 pages, a full frame every two ticks = 25 fps).

That fixes timing and correctness in software, without new hardware. A second I2C bus
for the OLED (`dtoverlay=i2c3`/…, free GPIO pins on the Robot HAT to be checked) stays
an option for shell v8.

### Phase 1 status

Parts 1 and 2 are built and run in the sim (`uv run sim`, body view in the dashboard):

- `hal/picrawler/body.py`: `BodyController`, pure logic. Breathing (z and a little
  pitch) plus gaze (yaw, pitch) on critically damped springs. Every pose is solved; if
  a joint would clamp, the pose is pulled back towards neutral until it fits. A
  deadband skips writes that change no servo noticeably.
- `PicrawlerMotion` runs it in a 50 Hz body thread. Clips (walk, turn, gestures, poses)
  take the servos over through a lock; the body moves only while the robot stands in
  the plain X and continues from there after a clip. Sitting, lying, resting and held
  looks keep it still.
- `look_at` feeds the body controller instead of the V1 dwell-and-snap follow. On the
  robot the camera turns with the body, so each sighting corrects part of the seen
  angle (`gain`) and the loop settles on the face; in the sim the fixed webcam maps
  the image position straight to an angle.
- The OLED eyes now get `look_at` too (V1 never moved them on the robot): the eyes jump,
  the body follows. Both return to straight ahead after `hold_s` without a target.
- `body:` in `config/default.yaml`; `config/pi.yaml` keeps it off until part 4.

Part 3 is built: `hal/picrawler/i2c_bus.py`, one `BusArbiter` for bus 1.

- Servo frames (`servo_write_all`, wrapped on the crawler instance, so clips and the
  body thread both go through it) and battery reads are *urgent*: whole, nothing in
  between, ahead of any waiting OLED write.
- OLED writes are *idle*: they run only while nobody urgent waits, one page at a time.
  An urgent user waits at most for the OLED write already on the wire.
- The body thread and the OLED writer log their numbers once a minute
  (`body: … Hz live, write p95 …`, `oled: … frames/s`).

Part 4, on the robot:

1. `make deploy`.
2. The phase 0 worst case again, now with the arbiter; compare with the 22 Hz run:
   `make body-spike SPIKE_ARGS="--minutes 2 --profile lively --oled --arbiter"`.
3. The app with the body on, for one run (`SHIKIGAMI_BODY=1`, no config change):
   `ssh -t <pi> "cd shikigami-core && SHIKIGAMI_CONFIG=config/pi.yaml SHIKIGAMI_BODY=1 uv run shikigami"`
   (stop the service first; Ctrl-C ends it; `systemctl --user start shikigami` after).
4. Pass: `body:` about 50 Hz with write p95 under 10 ms, `oled:` at least 15 frames/s,
   plausible battery values, and the body follows a face smoothly without swinging
   past it. Then tune `gain` / `omega` and switch `body.enabled` on in `pi.yaml`.

**Part 4, first run, 2026-12-10**: the service with `body.enabled: true` (now the
default in `pi.yaml`), 400 kHz, arbiter on, about 2 minutes with a face in view, talking.

| | Result | Target |
|---|---|---|
| Body rate | 49.1 Hz, 21 late ticks/min | ~50 Hz |
| Writes skipped by the deadband | 55 % | |
| Servo write p95 / max | 36.2 / 78.8 ms | < 10 ms |
| OLED | 9.4 frames/s, 40.7 pages/s | ≥ 15 frames/s |
| Face following | smooth (owner: "works nice") | smooth |
| Battery values | not logged | plausible |

The motion works and the rate holds, because a slow write never stalls the next tick.
But a servo frame takes about 9× as long as in the spike (4 ms), and the eyes reach
only 9 frames/s. Not yet clear whether that is CPU / GIL contention (camera, face
recognition, voice and eye rendering all run in the app, not in the spike) or bus
waiting. Next: log the arbiter wait separately from the write itself, and one short
run each with `SHIKIGAMI_BODY=0` / `1` for the V1 OLED frame rate as a baseline.

**Part 4, second run, 2026-12-10**: same setup, with the arbiter logging wait and hold
separately (about 1 minute after boot, so no `body:` / `reflex:` line yet).

| | p95 | max |
|---|---|---|
| Servo frame waits for the bus | 5.7 ms | 41.2 ms |
| Servo frame holds the bus | 36.9 ms | 77.2 ms |
| OLED write waits / holds | 7.2 / 6.9 ms | 158.6 / 27.4 ms |
| OLED | 10.0 frames/s, 54.2 pages/s | |
| App CPU | 292 % of 400 %, load 4.2 | |

**Cause: the GIL, not the bus.** Every servo write is its own system call; Python drops
the GIL for it and then has to win it back from the busy threads (camera, face
recognition, voice, eye rendering), which by default hand it over only every 5 ms. 12
writes x about 3 ms = the 37 ms measured. A probe on the Mac (12 syscalls next to two
busy Python threads) gave 80 ms per frame at the 5 ms default, 12.5 ms at 1 ms and
5.7 ms at 0.5 ms.

Fix: `gil_switch_ms: 0.5` (`sys.setswitchinterval` at startup), for the whole process;
it speeds up servo frames, gestures, OLED and battery reads alike. Not yet measured on
the robot. If it is not enough, the next step is one `I2C_RDWR` ioctl for all 12
servos (one GIL handover per frame instead of 12); that changes the bus protocol to
repeated starts and needs a test on the robot first.

The 292 % CPU is mostly perception; it does not block phase 1 but makes H6 (more
compute for vision) more important.

**Part 4, third run, 2026-12-10**: with `gil_switch_ms: 0.5`.

| | p95 | max |
|---|---|---|
| Servo frame waits for the bus | 3.7 ms | 12.6 ms |
| Servo frame holds the bus | 18.4 ms (was 36.9) | 33.6 ms |
| OLED | 11.9 frames/s (was 10.0) | |
| App CPU | 258 % (was 292 %) | |

**Phase 1 is done on the robot.** The owner judged the motion as good: smooth breathing,
smooth face following, the body thread at ~49 Hz. The < 10 ms write target and the
15 frames/s OLED target were not met and are dropped: the motion matters, the OLED
frame rate does not. `body.enabled: true` stays the default in `config/pi.yaml`.

Backlog (only if needed):

- **One `I2C_RDWR` ioctl for all 12 servos**: one GIL handover per frame instead of 12,
  probably 1–3 ms per frame. Changes the bus to repeated starts; test with the robot on
  a box first, behind a config switch with a fallback. Worth it if keyframe moves
  (walk, turn, dance: a frame every 10 ms, now up to 18 ms each) feel sluggish.
- Tuning `gain` / `omega` once the camera sees faces from the floor.
- The camera tilt (the camera sees mostly floor in the plain X): measure, then a
  permanent body pitch (up to about 11°) and/or a tilted camera mount (shell v8).

Still open from phase 0:

1. A run on a half-empty battery (about 7.4 V): this is where the old brownouts happened.
2. Why motion writes take about 2.4× as long as bench writes (same transactions, new
   values). Not important at 4 ms.

### Phase 2 status

Step 1, the body in the conversation, is built and tested in the sim and unit tests
(`body.conversation: true`):

- `VoiceSession` reports its status (`listening`, `thinking`, `speaking`, `idle`) to
  `motion.set_phase`. Listening starts on voice activity, so the body reacts before
  the transcript or the model.
- Postures per phase (`POSTURES` in `hal/picrawler/body.py`) on their own springs
  (~0.2 s to 63 %): listening = perked up, looking up, breathing held (quiet servos
  while the mic listens); thinking = looking away 7° to a random side, tilted, looking
  up; speaking = slightly up, plus motion with its own voice (pitch with loudness, small
  roll and yaw sway), from the speaker callback's RMS (`SpeakerActivity.level`).
- Nods while someone talks: the first after 2 s, then every 2.5–4.5 s.
- Procedural gestures on top (`GESTURES`): nod, double_nod, shake, tilt, perk, flinch,
  droop, nuzzle. Strong faces use them instead of the held `look up/down` clips
  (`BODY_GESTURES` in `app/loop.py`: love = nuzzle, surprised = perk, scared = flinch,
  sad/sleepy = droop, angry = shake); happy keeps the wave clip.
- With the camera on the body, gaze tracking now estimates the face from the whole pose
  sent, so posture offsets (looking away while thinking) are not tracked away.
- At the widest upward gaze plus the perked posture a gesture can push the pose out of
  reach; the fitting then shrinks the whole pose to about 70 % while the gesture runs.

Tested on the robot: the owner judged it as working well.

Step 2, sounds between words. A first version synthesized BD-X-style chirps and trills;
the owner found them too robotic and hard to read for someone who does not know Kogane.
Replaced by **short interjections in Kogane's own voice** (`sounds:` in
`config/default.yaml`):

- `voice/voice_lines.py`: the phrases per moment (`PHRASES`, German, several variants:
  "Hm…", "Huch!", "Oh, hey!", "Oh? Hallo?", "Ooh!", "Uaaah…", "Hehe."). Rendered
  **once** with the configured TTS voice over its REST API (ElevenLabs, OpenAI-compatible
  or piper-http), silence trimmed, stored as WAV in `data/voice_lines/<voice key>/`. The
  key covers provider, model, voice and its settings: a new voice gets its own folder.
  At runtime the files are only read: instant, no network, no cost per use.
- `make voice-lines` renders them on the Mac with the robot's config (`config/pi.yaml`
  and the same .env) and `make deploy` copies them to the Pi; a second run makes only
  what is missing. `make voice-lines-play` plays them all (`MOMENTS="yawn"` for some).
  (Until 2026-12-18 they were rendered on the robot itself.) Without files Kogane stays silent
  between words and logs the command.
- `app/sounds.py` decides when, locally and without the LLM: "Oh, hey!" when someone
  known arrives (the LLM's greeting by name follows), "Oh? Hallo?" for a stranger,
  "Ooh!" for a pet (70 %), "Huch!" on touch, a yawn at bedtime. A variant is never
  picked twice in a row.
- Never while the robot or someone speaks, never when told to be quiet, at most one
  line every 6 s.
- The "Hm…" while it thinks only now and then (owner's wish): only right after someone
  spoke (not after a tool call mid-turn), only when the answer takes longer than
  0.8 s, then with a 30 % chance, and at most once a minute.
- They go through the speech queue like the chime: the echo guard covers them and the
  body moves with them as with speech.
- "pleased" ("Hehe.") has no trigger yet: it waits for the touch pads (H4).

Tested on the robot, 2026-12-11: `make voice-lines` made the 19 phrases with the
ElevenLabs voice; "Oh, hey!" came 0.8 s after the owner came back into view, "Uaaah…"
at bedtime, and the "Hm…" stayed rare (four turns, four misses on the 30 % roll). Every
skipped line is logged with its reason (`no <moment> line: …`).

**Phase 2 is done.**

### Phase 3 status

Built and tested in unit tests and the sim (`affect:` in `config/default.yaml`):

- `brain/affect.py`: valence (-1..1) and arousal (0..1) plus three drives: **energy**
  (time of day: ramps up over 1.5 h from `wake_hour`, down over the 1.5 h before
  `bed_hour`; a battery under 30 % tires it), **social** (need for company: builds over
  about an hour alone, fades within minutes when someone is there or talks to it) and
  **boredom** (builds over ~20 min, anything new resets it).
- Events: someone it knows arrives (glad, livelier, less lonely), a stranger
  (livelier), a conversation turn, a pet, touch, "sei mal still" (a little down), and
  the LLM's own faces, which pull the mood towards them (its feelings feed back).
- The mood drifts back to a slightly content resting point (10 min time constant); long
  loneliness lowers that resting point. Saved in the memory store every minute and on
  stop; after a restart the time it was off is caught up (nobody was around).
- It shows:
  - **body** (`set_tone`, a slow layer): tired = lower, head down, slower and deeper
    breathing; happy and lively = higher, head up, quicker breathing;
  - **eyes** (`set_tired`): heavy upper lids under whatever face is shown;
  - **LLM**: `memory.set_mood` fills the prompt's "Current mood" (until now always
    "neutral"), e.g. "content, a bit tired, would like some company", with the rule to
    let it colour the tone without announcing it. The dashboard shows the same line.
- The app logs every change of the mood line (`mood: …`).
- The web page (`webcam.enabled`, on the robot `http://<pi>:8080/`) shows the mood line
  in its Mood row (before, on the robot, always "neutral") and bars for energy, wants
  company, bored, happy and lively; `/status.json` has them under `affect`.

Tested on the robot, 2026-12-11: the mood line follows the conversation ("calm" →
"content" → "content, lively") and shows on the web page. Fixed along the way: a noise
without a transcript left the phase on "listening", so it nodded every few seconds (now
back to idle, and nods stop after 20 s of listening anyway); and `look` answered like
someone describing a photo "taken from below" (the vision prompt now says the image is
its own low view, told in the first person).

**Phase 3 is done.** Still to watch on the robot: evening tiredness (from ~21:00) and
"would like some company" after an hour alone; both are tuning, not new work.

### Phase 4

Deferred until the hardware is there (touch pads MPR121, IMU BNO085). Both are I2C:
check the Robot HAT's free GPIO for a second bus before ordering, and plan their place
in shell v8.

### Phase 5 status

Built and tested in unit tests and the sim (`behaviour:` in `config/default.yaml`):

- `brain/behaviour.py` picks one activity twice a second from the situation and the
  inner state:
  - **engaged**: someone talks (or did in the last 30 s); nothing extra.
  - **dozing**: energy under 0.35 and 5 min without a conversation (with someone
    there only when even more tired). Posture "dozing" (sunk down, head low, slow deep
    breathing), sleepy face. A face, a pet, a touch or a voice wakes it: posture back,
    a perk, and "Hm?" / "Oh… hallo." (new voice lines, `waking`). It also wakes by
    itself when rested (morning).
  - **seeking**: someone it knows is there, `social` over 0.6 and 2 min quiet: the
    LLM starts a little chat (`AttentionPolicy.seek_company`, with all the usual gates
    and "don't say you're lonely"); at most every 20 min.
  - **watching**: someone or a pet in view; tracking follows, with a glance aside every
    15–35 s.
  - **looking around**: nobody there; a glance every 4–10 s, mostly upwards (where
    faces are from the floor), more often when bored, less when tired.
- The body's new `glance` wins over face tracking for its hold time, then tracking
  and the drift back take over. The eyes lead every glance.
- Start-up counts as the last conversation for dozing and seeking (no dozing off right
  after boot), not for "engaged".
- The web page shows the activity in a new row.

Next: `make voice-lines` (the new "waking" lines), then watch it on the robot.

### Phase 7 status

Started 2026-12-18, built and tested in unit tests (not yet on the robot):

- **`gesture` tool** (`brain/actions.py`): the LLM can nod, double-nod, shake, tilt,
  perk or nuzzle while it talks, with an intensity (0.3–1.5). Like `emote` it needs no
  second completion. Only while standing still on the body controller; it blocks the
  face's own gesture right after. flinch and droop stay tied to the scared / sad faces.
  The prompt asks for one now and then, not every turn.
- **The day in brief** (`memory/diary.py`): a "## Today" prompt section from the event
  log since midnight: who came by and when, unknown faces, pets, how often it talked,
  was touched or stopped for an obstacle, when it dozed (new `dozed` / `woke` events from
  the behaviour), and what it last saw with `look`. It may bring these up when they fit.
  The raw recent events no longer include `heard` and `sound` (noise, and the chat
  already has the words).
- **Speaking up out of boredom**: "seeking" now also starts when it is bored
  (`behaviour.seek_boredom`, 0.7) and awake, someone it knows has been quiet for
  `seek_after_s`: a remark about what it sees, a question about what they are doing, or
  something from today. Same 20 min cooldown and the same gates as the lonely chat.
  (With someone in the room loneliness falls within minutes, boredom keeps rising, so
  this is the case of someone sitting there quietly for a long time.)

Next: watch it on the robot (how often it gestures, whether the boredom remarks feel
natural or intrusive), then tune.

## Risks

- **Power.** Continuous motion adds steady current draw. Without H1, phase 0 may fail;
  with H1, the PowerGuard still protects the battery.
- **Servo write rate.** If the Robot HAT can't take 50 Hz writes for 12 servos, the
  BodyController drops to the highest stable rate, with springs smoothing in between.
- **Servo wear.** Continuous motion wears the servos faster. The deadband and small
  amplitudes limit it; keep spare servos.
- **Pi 4 compute.** Without H6, perception competes with the 50 Hz loop and walking.
  Phases 1–5 must run on the Pi 4; phase 6 assumes H6.
- **Odometry drift.** Room memory stays rough on purpose. Exact mapping is out of scope.
