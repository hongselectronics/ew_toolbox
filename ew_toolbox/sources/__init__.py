"""Sources: open receivers on the internet turned into one kind of IQ stream for every tool in the toolbox.

Each kind of receiver gets a small client that gives the same thing: samples, the tuning, the sample rate (as
stated and as measured), time stamps, and where the receiver is. Recordings are kept as SigMF.

- :mod:`.kiwi`: KiwiSDR receivers (worldwide, up to 30 MHz, GNSS-timestamped IQ): the public list, recording
  through KiwiSDR's own ``kiwirecorder.py``, and reading its WAV files with their GNSS time stamps.

Etiquette: each public receiver has a few listener slots. The clients keep sessions short, name themselves, and
skip a receiver that is full.
"""
