# Real-world skills

Kogane can look things up on the web and see and switch things in Home Assistant. Both
are tools for the LLM (`src/shikigami/skills/`); the model calls them, gets the result
and says the answer in its own words. Config: `skills:` in `config/default.yaml`.

## On every level, not only the LLM

Each skill call goes through `App._wrap_skill` (`app/loop.py`):

- **Tools panel**: the call and its outcome (`→ 4 results`, `→ refused: …`) in the sim
  dashboard and on the web page (new list under the bars).
- **Face and voice** while it looks something up (search, reading the house): a curious
  or focused face, and "Ich schau mal…" when the model hasn't said anything yet.
- **Body**: a small nod after a change in the house, a head shake when it was refused.
  The thinking posture holds while it waits (the turn isn't over yet).
- **Memory**: `searched` and `home` events; the prompt's "Today" section lists the last
  searches and house actions, so it can refer to them later.

**Weather** comes only from Home Assistant's weather entity. Without Home Assistant
Kogane says it can't check the weather; web search is told not to try (snippets carry
no reliable numbers).

## Web search (SearXNG)

[SearXNG](https://docs.searxng.org/) asks a few search engines (DuckDuckGo, Brave,
Google, Startpage, Qwant) and returns their results as JSON. No account, no key.

- It is part of the app: `scripts/setup-searxng.sh` (`make setup-searxng`) installs it
  into `.searxng/` (its own venv, pinned commit), and the app starts it as a child
  process on `127.0.0.1:8889` and stops it on exit. On the Mac for the sim; on the Pi
  `make deploy` installs it and the service starts it. Nothing listens on the network.
- Settings: `config/searxng.yml` (engines, timeouts, German results). Wikipedia is not
  in it: Wikimedia asks for a contact address in every request.
- About 90 MB of memory, ~0.6 s per search on the Mac, no CPU while idle.
- Not installed or not starting: Kogane runs without the `web_search` tool (log line).
- Snippets only: for things like the weather the result pages rarely contain the
  numbers. Home Assistant's weather entity is the better source.

## Home Assistant (MCP)

Home Assistant's own "Model Context Protocol Server" integration offers its Assist
tools (`GetLiveContext`, `HassTurnOn`, `HassLightSet`, `HassMediaPause`, ...) at
`/api/mcp`.

Setup:

1. HA: Settings > Devices & services > Add integration > *Model Context Protocol
   Server*.
2. HA: Settings > Voice assistants > Expose: pick what Kogane may see at all.
3. HA: your profile > Security > Long-lived access token.
4. `.env`: `HA_URL=http://<ha>:8123` and `HA_TOKEN=<token>`, then
   `DEPLOY_PUSH_ENV=1 make deploy` for the Pi.

**Tools on demand ("tool search").** HA's MCP server offers ~70 tools, and every
offered tool costs prompt tokens on every turn (all 71: ~13k tokens, noticeably
slower). So only the everyday ones are always offered (`home_assistant.tools`:
reading states, on/off, lights, climate, media, lists, calendar; ~1.4k tokens). All
others (`on_demand: ["*"]`: history, scenes, timers, `call_action`, config, ...) are
only *named* in the description of one extra tool, `find_tools`. When the model needs
one, it calls `find_tools(names=[...])` (or a keyword query), the session adds those
schemas to the context, and the very next completion can call them. Costs one extra
round trip (~1.5 s), only when it's needed; loaded tools stay for the session. The
same pattern as Anthropic's tool search tool, applied on our side so it works through
any OpenAI-compatible router. `exclude_tools` hides tools completely. HA's
`domain__` prefixes are dropped for the LLM.

**Cameras (`look_camera`).** HA's Assist doesn't expose cameras, so `GetLiveContext`
never sees them. `skills/cameras.py` reads every `camera.*` from HA's REST API, groups
them by place ("Parkplatz Live-Ansicht" + "Parkplatz Letzte Aufnahme" = "Parkplatz",
live first), fetches a snapshot from `/api/camera_proxy/<entity>` (same token), shrinks
it to `camera.snapshot_max_side` and asks the vision model (`perception.vision_model`)
with a house-camera prompt. The answer is spoken directly, like `look`. About 0.1 s
for the snapshot plus 1 s for the vision model. Off with
`home_assistant.cameras: false`; needs `perception.look`.

**Safety: one rule, Kogane never unlocks or opens a door** (`DoorGuard` in
`skills/home.py`), on top of HA's exposure list. Everything else is allowed,
including the admin tools.
- Door-like: every lock; covers of device class door, garage, gate; switches,
  buttons, scripts, covers and valves with an opener word in the name (`opener_words`:
  Öffner, Summer, open) or a door as last word (`door_endings` / `door_last_words`:
  Haustür, Garagentor, Tor, Gate; not "Haustür Klingel", not "Motor").
- Refused: `HassTurnOff` on a lock (HA's meaning: unlock), `HassTurnOn` /
  `HassSetPosition` on any other door-like thing, `call_action` with `lock.unlock`,
  `lock.open`, or an opening service (`turn_on`, `press`, `open_cover`, `toggle`, ...)
  on a door-like entity, or on areas / devices it can't check.
- Locking and closing are fine.
- Area-wide calls: the guard knows each door's area and floor (HA's template API)
  and, when the tool takes a domain, leaves the door domains out ("alles im Flur an"
  still works); otherwise it asks to name the device.
- Door list read from HA's REST API at start and every 10 min; if it can't be read,
  calls that could open something are refused (fail closed).
- `allow_control: false` makes it read-only; `HA_ENABLED=false` switches it off.
- Refusals are logged (`home: refused ...`) and the model says it can't do that.
