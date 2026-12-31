# VDSL2 leakage and the inverted sideband

Two checks for things that are not where they seem. `ew_toolbox.modclass.vdsl` finds VDSL2 leaking from telephone
lines, which raises the HF noise floor and looks like nothing but noise, and the mode namer tries every signal the
other way round as well, for a receiver tuned on the wrong sideband. After DecSIG (Arclamp, 2026), which has both;
no code taken.

```bash
ew-toolbox vdsl-check                     # the demo: leakage on 40 m with the band notched, and mirrored signals
ew-toolbox vdsl-check --input wide.sigmf-meta --centre-mhz 7.1
```

In Spyder, `examples/41_vdsl_sideband.py` runs the same in cells.

![VDSL2 leakage at 7.1 MHz: to the eye a flat floor with the 40 m band notched out; each tone of the grid read on or
off](vdsl/overview.png)

## VDSL2

VDSL2 (ITU-T G.993.2) sends discrete multitone (DMT) on telephone pairs: up to 4096 tones 4.3125 kHz apart, to 17.7
MHz (8.625 kHz apart to 30 MHz in profile 30a), as 4000 symbols a second. An unbalanced line radiates it. To the
eye it is a raised floor; band plan 998 (G.993.2 Annex B) turns it on and off by band (downstream DS1 138 kHz to 3
MHz, upstream US1 3 to 5.1 MHz, DS2 5.1 to 7.05 MHz, US2 7.05 to 12 MHz, DS3 12 to 17.664 MHz), and the modem
notches the amateur bands (G.993.2's RFI bands).

**Finding it.** Each DMT symbol is a 4.3125 kHz grid of tones, 231.9 us of useful part, with its last samples
copied in front as a cyclic extension, to make 250 us. So a box holding VDSL2 repeats itself 231.9 us later, at the
same point of every 250 us symbol and nowhere else. The check correlates the box with itself at that lag, folds the
product over the 250 us symbol, and compares the fold's peak with its median: 49 to 78 for the demo's leakage at 0
to 10 dB over the noise, 2 to 3.5 for white noise, found above 8. The comb itself does not show in a spectrum: 4000
symbols a second spread each tone over 4 kHz, so the tones fill the space between them.

**Each tone.** With the symbol's start found, a transform over each symbol's useful part puts every tone on its own
bin. A tone carried in most symbols is on; a tone that stays at the floor is off. With the box's real centre
frequency (`--centre-mhz`), each tone gets its number on the grid (tone n at n x 4.3125 kHz), its band of plan 998,
and the off tones that fall in an amateur band are listed as notches. The demo, 500 kHz at 7.1 MHz: found
(contrast 69), 35 of 105 tones on, DS2 29 on and 12 off, US2 6 on and 58 off, the 7 to 7.3 MHz band notched.

The mode namer knows VDSL2 too, as its 19th mode, proved by the same check.

## The inverted sideband

A signal received on the other sideband comes out mirrored about the tuned frequency: an FSK signal's mark and
space swap, FT8's Costas arrays run backwards, SSB voice turns into gibberish. Mirroring a box about its centre is
taking the complex conjugate, so the mode namer, when no proof passes, names the mirror image and adds "(inverted
sideband)" if a proof passes that way. `vdsl.sideband()` names a box both ways and says which one proves:

| Received | Verdict |
|---|---|
| FT8, mirrored | inverted: named FT8 (proved) once mirrored |
| SITOR-B, mirrored | either way: the code reads with the tones swapped, as an inverted character set would |
| FT8 as sent | as received |

FT8's proof had to learn which way round it is: the share of power in the Costas tones is now measured against each
symbol's whole spectrum, and must be half as much again as the same share with the spectrum reversed. As sent, the
arrays carry 59 % (mirrored, 26 %); white noise reaches 6 %; FT8 passes from 0 dB in its 50 Hz (4 of 5 at 0 dB, 5
of 5 at 3 dB).

## What is simplified

The leakage is generated, not recorded: its tones carry random QAM at one level, where a real line loads each tone
with as many bits as its noise allows and the leakage is shaped by the cable. The check needs a box at least eight tones
wide (a sample rate of 34.5 kHz or more); profile 30a's 8.625 kHz grid at 8000 symbols a second is checked for but
not generated, so that branch is untested. Only plan 998 is named; other plans (997, the 998 variants of Annex B) and the
Annex A and C plans are not.

## References

- ITU-T G.993.2, *Very high speed digital subscriber line transceivers 2 (VDSL2)*, 2019.
- ITU-T G.997.1, *Physical layer management for digital subscriber line transceivers*.
- DecSIG, Arclamp, 2026: github.com/CasualArclamp/DecSIG (the VDSL2 and inverted-sideband checks; GPL, no code taken).
