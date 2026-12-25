# Live from Command: Modern Operations

The spectrum analyzer ([`specan.md`](specan.md)) can follow a scenario running in Command: Modern Operations,
the Steam edition, live. CMO's commercial edition turns off Lua's file access and its outside connections, but
two things still work, and the bridge is built on them:

* `ScenEdit_RunScript` loads a script from CMO's `Lua` folder, reading it fresh every time;
* `ScenEdit_ExportInst` writes a unit file into the `ImportExport` folder, and its comment can hold any text.

A small script inside CMO writes a snapshot of the scenario into that comment every two seconds of scenario
time; `ew-toolbox cmo-live` watches the file and serves the analyzer on your computer with the scenario in it.

## Setting it up

```powershell
ew-toolbox cmo-install
```

That copies `ewtb_install.lua`, `ewtb_snap.lua` and `ewtb_uninstall.lua` into
`C:\Program Files (x86)\Steam\steamapps\common\Command - Modern Operations\Lua` (`--cmo` for another folder).

In CMO, open the scenario in the editor, open the Lua console and run:

```lua
ScenEdit_RunScript('ewtb_install.lua')
```

It adds an event, *EWTB bridge*, that runs `ewtb_snap.lua` every second (the script itself keeps to one
snapshot every 2 s of scenario time), and writes the first snapshot at once. Save the scenario to keep the
event; `ewtb_uninstall.lua` takes it out again. Then:

```powershell
ew-toolbox cmo-live
```

and open `http://127.0.0.1:8781/specan/?live`. Start or resume the scenario; the page follows the newest
snapshot. `--rx` picks the receivers by name (`--rx Hawkeye Growler`); otherwise the first eight units of
your side are offered, aircraft first. `--record FILE` keeps every snapshot, and `--replay FILE` plays them
back later without CMO. `--demo` plays a synthetic recording, to try the page without the game.

## What comes across

Each snapshot holds every platform of your side and every platform of any side with a sensor on, with its
position, and each active sensor's database id, role, type, range and name; and every emission your side has
heard in the last 30 s, with the contact and (as CMO gives it) the real unit behind it. The format is at the
top of `ew_toolbox/cmo/lua/ewtb_snap.lua`. The script only reads the scenario.

## What the analyzer makes of it

**From CMO's own database.** CMO ships its databases as SQLite files in its `DB` folder, and their sensor table
has, for most radars, the band, peak power, pulse width, PRF, beamwidths and scan interval, and for jammers the
power, gain and bandwidth. `cmo-live` opens them read-only, keeps the one whose sensor names match what the
scenario reports (each scenario uses one database, and ids differ between them), and gives each active sensor
its own numbers: the frequency (inside its listed band where the database gives only a band), the pulse, and
an ERP from the peak power and a gain worked out from the two beamwidths. An illuminator uses its illumination
fields. A jammer with a listed frequency range becomes noise over its bandwidth (the column reads as kHz).
Nothing from the database leaves your computer or goes into the repository; `--db FILE` picks a file and
`--no-db` leaves the database out.

**Generic, where the database says nothing.** CMO's Lua gives no frequencies or pulse parameters, so a sensor
the database does not describe becomes a generic emitter of one of four classes, chosen from its role code and range: search (1.2 to 1.4 or 2.7 to 3.1 GHz, long pulses, turning
every 6 to 12 s), surface and navigation (9.3 to 9.5 GHz), acquisition (5.4 to 5.9 GHz) and fire control
(8.5 to 9.9 GHz, short pulses at a high rate). The exact frequency, pulse and scan come from a hash of the
database id, so every radar of one type is on the same frequency and different types spread across the band.
None of it describes the real equipment; only the names come from the game, and they stay on your screen.

* A fire-control radar stares at the nearest platform of another side, taken as what it engages: CMO's Lua
  does not say what a radar is tracking.
* The loss on a path is free space plus diffraction over a smooth 4/3 Earth (ITU-R P.526) beyond the radio
  horizon; CMO's relief is not available to Lua.
* Positions are on a flat grid around your side's units, good to a fraction of a percent over a few hundred km.
* Radars, plus the jammers the database gives a frequency range for (sensor type 3002). Other sensor types are
  left out.
* The truth table marks an emitter **HEARD** when your side has an emission from it in the snapshot; the rest is
  what is on the air whether or not your side knows.

The page runs from your computer only: the copy on claude.ai cannot reach a local server.
