# Naming the HF mode

The [signal identifier](signal_id.md) names a modulation: "2FSK, 100 Bd, 170 Hz". `ew_toolbox.modclass.modes`
names the mode, "SITOR-B", from a library of 19 modes whose parameters come from their published standards, and
says how sure it is:

- **proved**: a test for something only that mode has passed: its character code reads, its sync pattern is there,
  its frame repeats at the right length, its cyclic prefix or line rate fits, or its rate and tones are exact;
- **probable**: the measurements fit the mode best, but no test could prove it, or the mode has no test here;
- **unknown**: nothing in the library fits, and the measurements are given instead.

A wrong name is the worst answer, so the namer would rather say unknown. The tuned frequency is never used: a box
carries none, and a frequency proves nothing. Military and government modes are named from their published
structure only; their traffic is not read. After DecSIG (Arclamp, 2026), which proves a name only by a known
sequence, frame or rate; no code taken.

```bash
ew-toolbox mode-id                       # one test signal of every mode, named
ew-toolbox mode-id --list                # the library, with each mode's proof test and source
ew-toolbox mode-id --input capture.sigmf-meta --centre-hz 1500 --width-hz 3000
ew-toolbox mode-id --curves --fading poor --trials 5
```

In Spyder, `examples/40_mode_id.py` runs the same in cells.

![FT8 at 3 dB with its three Costas arrays outlined; the autocorrelation of STANAG 4285 and MIL-STD-188-110 at 10
dB, each peaking at its own frame; the library](mode_id/overview.png)

## The library and its proofs

| Mode | Shows as | Proved by | Source |
|---|---|---|---|
| CW | CW | dits and dahs three dits long make up 85 % of the elements | ITU-R M.1677-1 |
| RTTY | 2FSK, 45.45 to 100 Bd, 85 to 850 Hz | 90 % of characters framed as ITA2 start-stop, at least 8 different characters | ITU-T S.1, ITU-R F.246 |
| SITOR-B / NAVTEX | 2FSK, 100 Bd, 170 Hz | 85 % of 7-bit words have four marks (random: 27 %), sent without a break | ITU-R M.476, M.625, M.540 |
| SITOR-A | 2FSK in bursts | bursts of 210 ms every 450 ms | ITU-R M.476, M.625 |
| DSC | 2FSK, 100 Bd, 170 Hz | 80 % of ten-bit words count their zeros right (random: 13 %) | ITU-R M.493 |
| HF packet (AX.25) | 2FSK or MSK, 300 Bd, 200 Hz | HDLC flags back to back after NRZI decoding | AX.25 v2.2 |
| PSK31 | BPSK | symbol rate within 0.5 % of 31.25 Bd | G3PLX, RadCom 1998 |
| FT8 | MFSK, 8 tones, 6.25 Hz, 6.25 Bd | the three 7x7 Costas arrays carry over 15 % of their symbols' power (noise: 6 %), half as much again as with the spectrum reversed | Franke, Somerville, Taylor, QEX 2020 |
| 2G ALE | MFSK, 8 tones | 8 tones 250 Hz apart at 125 Bd, within 2 and 4 % | MIL-STD-188-141B App. A |
| MIL-STD-188-110 serial | PSK, 2400 Bd | the signal repeats itself after 200 ms (or 66.7 ms at 1200 bps and below) | MIL-STD-188-110C |
| STANAG 4285 | PSK, 2400 Bd | the signal repeats itself after 106.7 ms, its 256-symbol frame | STANAG 4285 |
| HFDL | PSK, 1800 Bd | (no test here: probable only) | ARINC 635, ICAO Doc 9741 |
| DRM | Multicarrier | the cyclic prefix fits one of the useful symbols of modes A to D (24, 21.3, 14.7, 9.3 ms) | ETSI ES 201 980 |
| Weather fax | FM | the frequency repeats line by line at 60, 90, 120 or 240 lines a minute | WMO-No. 386, ITU-T T.15 |
| Time signal (WWV style) | AM | a 1 kHz mark every 1.000 s, standing 4.5 times over the folded second's median | NIST SP 432, ITU-R TF.460 |
| VDSL2 leakage | Multicarrier, SSB or AM, 40 kHz wide or more | the box repeats itself one 231.9 us useful part later in every 250 us symbol ([details](vdsl_sideband.md)) | ITU-T G.993.2 |
| AM broadcast, SSB voice, chirp | AM, SSB, Chirp | (no test: probable only) | |

MIL-STD-188-110 and STANAG 4285 are both 2400 Bd scrambled PSK about 2.5 kHz wide and look alike to any measurement
of the modulation; their frames tell them apart. MIL-STD-188-110 at 2400 bps sends 32 data symbols and 16 known ones
in each 48-symbol frame, and its scrambler repeats every 160 symbols, so the known symbols repeat every 480 symbols,
200 ms; STANAG 4285 starts every 256-symbol frame with the same 80-symbol sync. The test signals use their own known
sequences, not the standards' (the proof needs only that they repeat).

How a name is reached: the identifier's measurements are scored against every mode (class, rate, shift or spacing,
tones, width; a start-stop rate seen at twice its value is allowed for). The best candidates' proofs run. A mode
whose proof reads the signal's own structure is also tried when fading has fooled the identifier's class, as long as
the tones (FSK) or the width (PSK) fit. A passed proof gives "proved"; a mode with no test gives "probable" at three
quarters of its fit; a failed proof counts against the mode. When nothing reaches a third, the answer is unknown,
with the four nearest modes and why.

When no proof passes, the namer tries again on the box's mirror image (its complex conjugate), which is what a
receiver on the other sideband hears; a proof that passes that way gives the name with "(inverted sideband)"
added. See [the inverted sideband](vdsl_sideband.md#the-inverted-sideband).

## How well it works

One test signal of each mode at 15 dB in its occupied bandwidth: all 19 named right, 15 proved (the other four have
no test). Five test signals of each mode at each SNR, in white noise and the [HF fading](hf_fading.md) channels of
ITU-R F.1487 (SNR in the occupied bandwidth; for SITOR's 300 Hz, 20 dB is 10 dB in 3 kHz):

| Channel | 5 dB: right / wrong / unknown | 10 dB | 20 dB |
|---|---|---|---|
| white noise | 36 / 0 / 59 | 73 / 0 / 22 | 95 / 0 / 0 (75 proved) |
| good (0.5 ms, 0.1 Hz) | 18 / 0 / 77 | 39 / 7 / 49 | 56 / 3 / 36 |
| moderate (1 ms, 0.5 Hz) | 14 / 0 / 81 | 30 / 4 / 61 | 56 / 0 / 39 |
| poor (2 ms, 1 Hz) | 20 / 0 / 75 | 32 / 2 / 61 | 48 / 2 / 45 |

of 95 signals each (19 modes). In white noise no name was wrong at any SNR. Through fading, a wrong name came 0 to
7 times in 95 and unknown took the rest. Most wrong names are "SSB voice, probable": fading smears HFDL,
MIL-STD-188-110 or STANAG 4285 into a shape the identifier calls SSB and no proof contradicts it. Twice, at 10 dB in
the good channel, a faded SITOR-B was "proved" CW: deep fades key its tones on and off in something like Morse
timing. The modes that hold up are those proved by structure that fading spares: STANAG 4285 and MIL-STD-188-110
(a repeating frame), DRM (a cyclic prefix), 2G ALE (its tone grid), and SSB and chirps (shape). The ones read
through bits (SITOR, DSC, RTTY, packet) and those named from envelope timing (CW, SITOR-A, time signals, weather
fax) fall to unknown in fading, because neither the identifier nor the bit reader equalises the channel; a modem
for one known mode, which does, would decode many of them. FT8 is proved in 5 of 5 at 20 dB and 4 of 5 at 10 dB in
white noise, and 2 or 3 of 5 at 20 dB through fading.

**[Every test signal on one page](https://hongselectronics.github.io/ew_toolbox/recognition/)**: a larger run, 10
test signals per mode and SNR from 0 to 30 dB in each of the four channels (4,560 in all, made by
`tools/build_recognition.py`), as a heatmap by mode and SNR, a confusion matrix of what each mode was named, and
the reliability diagram below. Over all of them 45.0 % were named right (33.2 % proved), 2.0 % wrongly, and 53.0 %
left unknown. It shows the patterns the table above cannot: AM broadcast at 30 dB often reads as a time signal (a
strong carrier's steady envelope folds into marks a second apart), and HFDL, the one PSK mode with no proof test, is
the one most often called SSB voice.

### Can its confidence be believed?

If a confidence means what it says, names given at 80 % are right 80 % of the time. Over the 2,144 named answers:

| What the namer said | Answers | Its confidence | Share right |
|---|---|---|---|
| proved | 1,555 | 96.5 % on average | 97.4 % |
| probable, 55 % or more | 528 | 75 % | 97.3 % |
| probable, under 55 % | 61 | 45 % | 36.1 % |

"Proved" is about right; "probable" undersells itself, and the weakest probable names oversell themselves. Each name
now also says how often names like it were right in the tests (`Naming.chance_right`, from `modes.CHANCE_RIGHT`), for
example "SSB voice: probable (75 %; names like this were right 97 % of the time in tests)". Fitted on the even trials
and scored on the odd ones, this correction cut the expected calibration error from 6.1 to 1.4 points and the Brier
score from 0.051 to 0.039. It holds for signals drawn like the test signals, evenly over modes, SNRs and channels; a
real band, with its own mix of modes and levels, would give other shares. Run `python tools/build_recognition.py`
after changing the namer; `tests/test_recognition_page.py` fails when the page's data no longer matches the code.

## What is simplified

The library has 19 modes; DecSIG names 93. There is no decoding beyond the bit reader's character codes and nothing
equalises a fading channel; the proofs of FT8, MIL-STD-188-110 and STANAG 4285 need their full frame in the box (12.6
s, 200 ms and 107 ms); HFDL, AM broadcast, SSB and chirps have no test and stay probable; and the test signals are
built from the standards' parameters, not recorded on the air.

## References

- ITU-R M.1677-1, *International Morse code*, 2009.
- ITU-T S.1, *International Telegraph Alphabet No. 2*; ITU-R F.246, *Frequency-shift keying*.
- ITU-R M.476-5, M.625-4, M.540-2 and M.493-15 (SITOR, NAVTEX, DSC).
- AX.25 Link Access Protocol for Amateur Packet Radio, version 2.2, TAPR, 1998.
- P. Martinez G3PLX, "PSK31: a new radio-teletype mode", *RadCom*, December 1998.
- S. Franke, B. Somerville and J. Taylor, "The FT4 and FT8 communication protocols", *QEX*, July/August 2020.
- MIL-STD-188-141B, *Interoperability and performance standards for medium and high frequency radio systems*,
  Appendix A, 1999 (approved for public release).
- MIL-STD-188-110C with Change 1, *Interoperability and performance standards for data modems*, 2012 (distribution A).
- STANAG 4285, *Characteristics of 1200/2400/3600 bits per second single tone modulators/demodulators for HF radio
  links*, NATO, 1989.
- ARINC 635, *HF data link protocols*; ICAO Doc 9741, *Manual on HF Data Link*.
- ETSI ES 201 980, *Digital Radio Mondiale (DRM); system specification*.
- ITU-T G.993.2, *Very high speed digital subscriber line transceivers 2 (VDSL2)*, 2019.
- WMO-No. 386, *Manual on the Global Telecommunication System*; ITU-T T.15.
- NIST Special Publication 432, *NIST time and frequency services*, 2002; ITU-R TF.460-6.
- DecSIG, Arclamp, 2026: github.com/CasualArclamp/DecSIG (the "proved / probable" naming; GPL, no code taken).
