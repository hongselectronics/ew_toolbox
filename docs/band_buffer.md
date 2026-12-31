# The last minute of the band, boxed and named after the fact

`ew-toolbox band-buffer` (`ew_toolbox/search/retro.py`) keeps every sample of the whole band for the last minute
(or however long you choose) and lets you analyse any box on its waterfall, even when the signal went off the air
half a minute ago. A receiver that identifies only what it is tuned to, and only while it is on the air, misses a
two-second burst you noticed too late. This is the idea behind [SignalAssassin](https://gergltd.com/signalassassin/)
(Isaac Gerg), which keeps 60 s of the band; no code is taken from it.

![A minute of simulated band with ten signals coming and going, each boxed and named by itself, and a BPSK burst
boxed 51 s after it ended](band_buffer/minute.png)

```bash
ew-toolbox band-buffer                                   # a simulated minute of 96 kHz of band
ew-toolbox band-buffer --box 6,9,-31000,-28000           # and your own box: seconds, Hz from the centre
ew-toolbox band-buffer --input capture.sigmf-meta --seconds 30
```

## The parts

- **`BandBuffer(fs, seconds, centre_hz)`** is a ring buffer of complex samples fed block by block (`push`, or
  `feed` with any iterator of blocks), from a recording, an SDR or an internet receiver. It knows the time of every
  sample it holds, keeps times right when a source reports dropped samples (they are held as zeros), and refuses a
  time that has been overwritten or hasn't arrived. `box(t0, t1, f_lo, f_hi)` cuts a box out: moved to zero,
  filtered and decimated. Memory is 8 bytes a sample: a minute at 96 kS/s is 46 MB, at 1 MS/s 480 MB.
- **`auto_boxes(buf)`** finds the signals by itself:
  1. a noise floor per frequency from the lower quarter over time, and bins 4 dB over it;
  2. runs of such bins in each row of the waterfall, tracked across rows by the search receiver's tracker with a
     1 s hang time, so that Morse gaps and speech pauses don't split one signal into many;
  3. tracks that overlap in time and frequency joined (a sweep leaves several);
  4. each box widened to where its own long-time average still stands 1 dB clear of the floor, which catches an
     AM signal's sidebands that no single row shows. Widening stops at 1.5 widths, and never runs into another
     signal's box.
- **`identify_box(buf, box)`** pads the box with some noise either side (not into a neighbour that is on the air at
  the same time) and hands it to the [signal identifier](signal_id.md).

## The demo

A minute of 96 kHz of band with ten signals coming and going: CW, BPSK, SSB, 8-tone MFSK, FM, QPSK, a chirp, 2FSK,
DRM-like OFDM and AM, at 10 to 15 dB in their occupied bandwidths. It is fed into the buffer in 0.1 s blocks, as a
receiver would deliver it. All ten are boxed and named right. The BPSK burst went off the air at 9 s; a box drawn
round it at 60 s still names it BPSK, from memory.

What it doesn't show yet: signals that overlap in frequency at the same time, real recordings, and a live source
feeding the buffer. A source delivers blocks the same way; the internet receivers in [sources.md](sources.md) can
be fed straight in.
