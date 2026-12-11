# PiCrawler mech shell

3D-printable one-piece shell for a **SunFounder PiCrawler** (Raspberry Pi + Robot HAT, 4-legged).
It covers the head and the whole top (Pi, HAT, cables); legs stay free. Mech / sci-fi style.
The face is a **tilted visor with a 1.3" OLED** showing animated eyes (the owner already has the eye code);
the ultrasonic sensor and camera sit below the visor in a recessed, slatted "mouth" grille.
A USB mini-mic plugs straight into a Pi USB-A port and pokes out of a window in the right side wall. Owner has a 3D printer.

Current version: **v7**: v6 geometry plus 3-colour accents for a Bambu Lab P2S + AMS (black body, yellow + white accents).
Built at 0.35 mm.

**v9 (after the first fit test, 9 Dec):** it fits and screws on. Changes: jaw 5 mm narrower each side (`JAW_X` 15.5);
asymmetric box with room for the cables round the HAT (`CABLE_GAP` 5 mm beyond the Pi's USB/LAN ports on the left and the Pi/HAT edge on the right, 8 mm rear, ~7 mm front;
the +1 cm version made the legs touch);
cable room 45 → 35 mm, so the top drops to z 107; screen 10 mm higher (`Z_TILT` 64, the most that fits under the top),
visor upright (0°) so the OLED snap fingers clear the front-left screw post.
Camera window 12 × 10 mm at z 39 (the lens sits 5 mm lower than estimated).
USB/LAN ports are on the robot's right (the viewer's left), so the mic window moved to the left wall, where it merges with the switch slot.

**v8 (after the first test print):** the plugs need ~45 mm above the HAT (`CABLE_H`), so the shell top is at z 117.
The 15 mm standoffs stay; the printed screw posts reach down to them (z 82), counterbores ~27 mm deep (use a long 2 mm hex key / screwdriver). Screw pattern moved 10 mm to the right seen from the front (`HOLE_X0`, measured L 4 / R 24 mm from the
camera-bracket edges to the front HAT screws: the Pi board is centred on the robot, its holes are not).
Knock-on fixes: visor tilt 12° → 3° and a vertical "forehead" above the brow (the OLED corner and the visor hit the front-left
standoff), corner chamfer 12 → 6 mm (Pi/HAT corners on the right), clearance columns for the real standoffs.
`python picrawler_shell.py 0.35 --test` builds `picrawler_shell_test.stl`: one colour, 1.2 mm walls thinned from the outside
(inner fit identical), big windows, ~39 g instead of ~79 g. Use it until all measurements are confirmed.

## Files
- `picrawler_shell.py`: the whole model. Signed distance fields on a voxel grid, then marching cubes, then binary STL.
  All dimensions are parameters at the top. `python picrawler_shell.py 0.35` builds the final model,
  `0.8` builds a quick preview.
- Outputs (all in print orientation):
  - `picrawler_shell.3mf`: **multi-colour print file**. One object with 3 parts, already assigned to filaments 1/2/3.
  - `picrawler_shell_{black,yellow,white}.stl`: the same 3 parts as separate STLs (fallback, see Printing).
  - `picrawler_shell.stl`: the whole shell in one colour.
- `tools/check_print.py <res>`: must report **0 floating islands** and **0 non-manifold edges** (whole shell and each colour part)
  before you print. It also reports how many layers need filament swaps.
- `tools/preview.py`: shaded 4-view render of the last build in filament colours, written to `shell_preview.png`.
- `tools/render_mounted.py`: the shell on a simplified PiCrawler model. Run `python picrawler_shell.py 0.5` first.
- Requirements: `numpy scipy scikit-image matplotlib`. No OpenSCAD or CAD needed.

## Coordinates (mm)
X = width (right +), Y = depth (**front = -Y**), Z = up. **Z = 0 is the underside of the robot's bottom metal plate.**
The STL is exported **upside down** (flat top on the bed, Y mirrored), so it prints without supports.

## Measured robot (owner, ruler, ±1 mm)
| | value | used for |
|---|---|---|
| A gap between the front leg servos | 43 | jaw width ±20.5 |
| B sensor eye centre-to-centre | 25 | |
| C table → underside of bottom plate | 2 | |
| D table → sensor eye centre | 14 | eye z = 12 |
| E table → camera lens centre | 46 | camera z = 44 |
| F table → top of Robot HAT | 69 | HAT top z = 67 |
| G camera bracket width | 30 | |
| H Pi/HAT stack width | 85 | shell half-width 47 |
| I free space between legs at HAT height | 160 | |
| J / K HAT screw spacing | 58 / 48 (Pi standard 58 × 49) | posts at ±29, ±24.5 |
| L front HAT screws → sensor eye tips | 11 | face plane y = -38.5 |
| M HAT depth | 58 | |
| N HAT left edge → USB-C | 24 | rear slot |
| O HAT rear edge → power switch | 25 | left side slot |
Note: the ultrasonic sensor sits **recessed between the front servos** (deeper than the servo fronts).

## Design (v6)
- Shell is 94 × 74 × 74 mm, about 45 cm³ (~56 g PLA). Wall 2.2 mm, face 2.5 mm.
- **Mounting:** the 4 top nuts of the Pi/HAT stack are replaced by M2.5 × 15 mm standoffs (peg + socket).
  The shell screws on from the top with **M2.5 × 12 mm** cylinder-head screws in deep counterbores
  (head seat at z 89.5, ~4.5 mm of thread in the standoff). Posts are r 4.2 mm.
- **Face:** the lower plate (z 22–50) sits between the front servos, 0.5 mm in front of the sensor tips.
  It ends just above the sensors, so the sensors sit exposed but in shadow. Camera window 20 × 14 at z 44.
  Slatted grille band. The visor tilts back 12° above z 54 and has a raised angular frame,
  a brow ridge and cheek plates (45° tops so they print).
- **OLED:** BerryBase **OLED-12864-B** (1.3", 128 × 64, SH1106, **I2C**, blue, board ~36 × 34 mm, 4 pins on the top edge).
  Board measured 33 × 33 × 3 mm; the pocket stays at the datasheet size 36 × 34 × 3.2, which fits it perfectly (test print). Snap mount behind the visor (v8): put the bottom edge in first, down behind the two bottom lips onto the stops, then push the top
  edge forward until the two corner snap fingers click in behind the board (lip overlap `SNAP` 1.2 mm, 0.2 mm play). Pins point
  backwards from the middle of the top edge, clear of the fingers. To remove it, bend the fingers outwards. PLA fingers: fine for a few
  insertions, not hundreds. Window 32 × 18,
  centred 17.5 mm up the visor; board centre 19.5 (the screen sits below the board centre). **Not verified with the real part yet.**
- **Mic:** window 22 × 12 mm in the right side wall (`MIC`: y −11..11, z 58.5..70.5), in front of the Pi's upper USB-A port.
  The mic plugs directly into the Pi (no extension). Put the shell on first, then push the mic in through the window.
  Pi 4 and Pi 5 both have a USB-A stack ~1 mm off the board centre line, so y = 0 fits either way round.
  (v6 had a top slot fed by a 15 cm extension, but the extension's plug sticks out 3–5 cm from the port and the side wall is only ~2 mm away.)
- **Openings:** USB-C slot at the rear (x -16..-1, z 61..77), power-switch slot on the left (y -6..14, z 61..77), top vents.
- ~27 mm above the HAT is left for cables (the owner should tie the servo cables down flat).

## Colours (v7)
Black body, yellow + white accents. Each colour is its own closed part. The parts touch but do not overlap.
Every layer with more than one colour costs a filament swap (purge + ~1 min), so the accents stay in a few narrow height bands:
| accent | colour | height (robot z) | notes |
|---|---|---|---|
| hazard panel on the top, rear (yellow frame + diagonal stripes) | yellow | 95–96 | 1 mm deep inlay (`INLAY_D`), first layers on the bed |
| two forward chevrons on the top, front | white | 95–96 | same inlay |
| brow ridge over the visor | yellow | ~84–90 | the whole ridge |
| hazard belt round the lower rim (diagonal stripes, `STRIPE` period) | yellow | 45–51 | outer 3 mm of the wall, not on the face plate |
| pinstripe above the belt (`PIN_Z`) | white | 52–53.2 | |
- About 55 of 370 layers (0.2 mm) have 2 colours and about 3 have all 3. Everything else is black only.
- `VISOR_ACCENT = "white"` or `"yellow"` colours the raised visor frame too. It looks great, but it adds ~150 multi-colour layers
  (much more purge and print time).
- `COLOURS` sets the preview colours and the AMS slot order: 1 black, 2 yellow, 3 white.

## Printing (Bambu Studio / OrcaSlicer, P2S + AMS)
1. Load the AMS: slot 1 black, slot 2 yellow, slot 3 white (PLA). Open `picrawler_shell.3mf`.
   The object should show 3 parts with filaments 1/2/3. Map them to the matching AMS slots when you send the print.
   If the 3MF opens without parts or colours, use the fallback: select all three `picrawler_shell_*.stl` at once, import them,
   answer **Yes** to "load as a single object with multiple parts", then set the filament per part in the object list.
2. It prints top-down, with no supports (same as v6). Keep the prime tower on.
   Optional: "Flush into objects' infill" saves little here (the walls are thin).
3. White over black needs the full 1 mm inlay to stay opaque. Don't reduce `INLAY_D` below ~0.8 mm.

## Wiring
OLED → Robot HAT I2C pins with 4 female–female jumpers: VCC → 3.3V, GND → GND, SDA → SDA, SCL → SCL.
No soldering. If the HAT only has a small Qwiic/SH1.0 I2C socket, a Qwiic → female-jumper cable is needed instead.
The mic plugs directly into the Pi's upper USB-A port on the right side. The 15 cm extension is no longer used.

## Parts ordered (BerryBase, 27,69 € incl. shipping)
OLED-12864-B display · DUPK-SET-20 jumper set 20 cm · 4× TFM-M2.5X15 standoffs · 4× M25X12D7985 screws M2.5 × 12 · Delock D82776 USB extension 15 cm.

## Lessons / gotchas
- After every change, run `tools/check_print.py`. Past causes of floating regions in the upside-down print:
  holes cutting through a plate edge, details touching the face by less than one voxel (overlap them ≥ 0.4 mm),
  overhanging ledges (give them 45° tops), and the carapace hollow eating into the tilted visor
  (`car_in` must stay behind the face plates).
- Keep feature overlaps ≥ 1 voxel at 0.35 mm, or parts disconnect.
- The slicer (Bambu/Orca-type) printed the v1 warning "floating regions"; v2+ fixed that.

## Open items / next steps
1. Test-fit before the full print: cut out just the face with the slicer cut tool. Check camera lens depth (assumed ≈ sensor tip depth)
   and that the front servos/brackets stay below z 50 (where the wide upper head starts). Neither is measured yet.
2. When the OLED arrives: check where its screen sits in the window and shift `OLED_W_C` / `MOD_W_C` if needed.
   Confirm the board size and the pin position.
3. **Before printing, check the mic window on the robot:** which side the Pi's USB-A ports face (`MIC['side']`, +1 = right),
   the centre of the port you use (y from the board centre, z = table height − 2), and that the mic body fits 22 × 12.
   Also check the femurs don't hit the mic when the hips swing towards the side.
   Also check the Pi's USB ports (which overhang the board by ~2–3 mm) clear the 44.8 mm inner half-width.
4. If the cables are tied down, `TOP_Z` can drop 10–15 mm.
5. Optional: paint the grille matte black so the sensor holes disappear.
6. The 3MF was checked against the layout Bambu Studio 2.09 writes, and it parses fine there.
   It was not opened in the GUI yet (the Bambu CLI crashes on any project 3MF that has no full project settings).
   Check that the 3 parts and their filament numbers show up on first import.
