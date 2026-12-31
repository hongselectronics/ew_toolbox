# Radar cross section of antennas

An antenna is built to catch a radar's wave, so it also hands it back. `ew_toolbox.array.rcs` works out how much:
one antenna and the load on its port, then a phased array with its radiators, phase shifters and T/R modules, then
surfaces that cancel the echo by laying two reflectors in a checkerboard. It follows Liu, Jia and Gong, *Antenna
Radar Cross Section: Theory and Design* (Springer, 2025), ch. 2, 4, 8 and 9, with Hansen's and Green's scattering
formulas. Everything is monostatic and narrowband, with no mutual coupling.

```bash
ew-toolbox antenna-rcs --part load           # one patch: structural and antenna modes against its load
ew-toolbox antenna-rcs --part array          # a 32 by 32 array: the three terms, Bragg and quantization lobes, tilt
ew-toolbox antenna-rcs --part checkerboard   # two reflectors in a checkerboard; AMCs; polarization-rotating cells
ew-toolbox antenna-rcs --part range          # how far away a radar detects the array, face-on and tilted
```

In Spyder, `examples/37_antenna_rcs.py` runs the same in cells. The phased-array part also runs in a browser:
**[drag a phased array's echo](https://hongselectronics.github.io/ew_toolbox/echo/)**, the same model in
JavaScript (`docs/echo/js/model.js`; it agrees with `array_rcs` to 1e-11 dB).

## One antenna and its load

The field an antenna scatters with a load ``Z_l`` splits into two parts (the book's eq. 2.48):

```
E_s(Z_l) = E_s(Z_c) + Gamma_l / (1 - Gamma_l Gamma_a) * b0 * E_t1
```

The **structural mode** ``E_s(Z_c)`` is what it scatters with a matched load: the metal as a lump. The **antenna
mode** is what the load reflects back up the line and the antenna radiates again through its own pattern, with the
multiple reflections between the load (``Gamma_l``) and the antenna's own mismatch (``Gamma_a``). With a fully
reflecting load the antenna mode alone has an RCS of ``G^2 lambda^2 / (4 pi)`` (eq. 3.11): gain counts on the way in
and again on the way out. `split_modes` separates the two from measurements with a matched load, a short and an open.

![One patch's RCS against the phase of a lossless load, and over the load's whole reflection coefficient](antenna_rcs/load.png)

A 7 dBi patch at 10 GHz has an antenna mode of -27.5 dBsm. With the structural mode taken as -29.7 dBsm, 150 degrees
from it (the phase between the two depends on the antenna and the reference plane; this is an example):

| Load | ``Gamma_l`` | RCS |
|---|---|---|
| matched, 50 ohm | 0 | -29.7 dBsm (the structural mode alone) |
| short | -1 | -22.8 dBsm |
| open | +1 | -33.3 dBsm |
| 75 ohm | +0.2 | -31.8 dBsm |
| lossless reactive, best and worst phase | ``e^(j phi)`` | -40.4 to -22.5 dBsm |

A load with ``|Gamma_l| = 0.77`` at -30 degrees cancels the echo completely: the antenna mode then equals the
structural mode and opposes it. That holds at one angle and one frequency, since both modes change with each. With
the antenna itself mismatched (``Gamma_a = 0.3``) the multiple reflections move the best load and flatten the swing
(-32.1 to -23.3 dBsm). The book's ways to cut the antenna mode follow from the formula: a load near a short
circuit, a pattern null toward the threat, or a polarization the antenna does not receive.

## A phased array

With identical elements and no coupling, the antenna-mode echo of an active array is the sum over elements of the
reflection each one sees, with the two-way path phase. That reflection splits in two (eq. 4.27 to 4.30):

* a part reflected in front of the phase shifters (at the radiator and its match), the same for every element: the
  **reflection term**. It has no scan in it, so it peaks in the mirror direction, like the plate;
* a part reflected behind them (at the T/R module's limiter or LNA), which passes each phase shifter twice: the
  **phased term**. With reciprocal phase shifters its phases are the transmit phases doubled, so in the monostatic
  direction it peaks where the beam points. With non-reciprocal ones (``t = -1``) the two passes cancel and it
  joins the reflection term.

The face itself is the **structural mode**: here a metal plate by physical optics, ``4 pi A^2 / lambda^2`` at normal
incidence. The cells of a plate fill it completely, so the plate has no Bragg lobes; the antenna-mode terms are sums
of point-like reradiators and do.

![A 32 by 32 array at 10 GHz: the three terms with the beam at 30 degrees; Bragg lobes at a spacing of 0.8
wavelength; quantization lobes from 3-bit phase shifters; a tilted array seen from the platform's normal](antenna_rcs/array.png)

32 by 32 patches half a wavelength apart at 10 GHz (0.48 m square), beam at 30 degrees, radiator reflection 0.2, T/R
module reflection 0.3:

| Term | Peak | Where |
|---|---|---|
| structural (the face as metal) | 28.7 dBsm | 0 deg, the mirror direction |
| reflection term | 14.7 dBsm | 0 deg |
| phased term | 15.7 dBsm | 30 deg, the beam |

**Bragg lobes.** Both antenna-mode terms peak wherever ``sin(theta) - sin(theta_0) = m lambda / (2 d)`` (eq. 4.31 to
4.34): the grating-lobe rule with half the spacing, because the path is two-way. With cells 0.8 wavelength apart
(a beam has no grating lobe until 14 degrees of scan) the reflection term has lobes at -38.7, 0 and +38.7 degrees,
and the phased term at -48.6, -7.2 and +30 degrees with the beam at 30. At half a wavelength the reflection term is
clear, but the phased term always has one Bragg lobe in real space once the beam leaves broadside, held down only by
the elements' pattern:

| Beam at | 10 deg | 20 deg | 30 deg | 40 deg | 50 deg |
|---|---|---|---|---|---|
| Phased-term Bragg lobe | -56 deg, -9.7 dB | -41 deg, -3.8 dB | -30 deg, 0 dB | -21 deg, +3.4 dB | -14 deg, +7.2 dB |

(relative to the echo at the beam). Past 30 degrees of scan the Bragg lobe is the bigger of the two, because it lies
nearer the elements' broadside. Keeping it out of real space would take ``d < lambda / (2 (1 + sin(theta_max)))``.
The book also points out that at a multiple ``p`` of the operating frequency the same array factor puts lobes at
``p (sin(theta) - sin(theta_i)) = 2 m``: out of band, grating lobes become real.

**Phase-shifter bits.** Quantization errors are doubled in the phased term. With the beam at 20 degrees the highest
echo lobe away from the beam and its Bragg lobe is -20.0 dB with continuous phases and -7.8 dB with 3-bit phase
shifters.

**Oblique installation** (ch. 4.5). Tilting the face back 20 degrees sends both mirror-direction terms away from a
radar on the platform's normal. What reaches it then is sidelobes: the plate's and the antenna mode's. Highest echo
within 5 degrees of the platform's normal, beam at the face's broadside (face-on it would be 22.7 dBsm):

| Weights | Face reflects as metal | Face hidden (structural mode removed) |
|---|---|---|
| uniform | -7.0 dBsm | -5.5 dBsm |
| Taylor 35 dB (in the T/R modules, so twice in the echo) | -2.4 dBsm | -13.1 dBsm |
| density-tapered, 66 % of the columns kept | +5.1 dBsm | +3.8 dBsm |

Tilting takes about 30 dB off. Beyond that, low sidelobes only help once the face itself stops reflecting (with an
absorbing or frequency-selective treatment, which this model only switches off); with a bare metal face its edges
set the level. The book recommends density-tapered sparse arrays for sidelobe control with fewer modules; in this
model, thinning to two thirds of the columns saves a third of the modules but raises the echo in the sector by
about 10 dB over a full uniform array, through the random sidelobes of thinning (see the
[array guide](array.md#arrays-on-curves-and-thinned-arrays)).

## How far away a radar sees it

RCS turns into distance through the radar range equation,
``R^4 = P G^2 lambda^2 sigma / ((4 pi)^3 k T0 F B L SNR)``, with the SNR a detection needs from Albersheim's formula.
For a generic X-band pulse radar (10 GHz, 10 kW peak, 35 dB antenna, 1 us pulse, noise figure 4 dB, losses 6 dB, 16
pulses integrated), Pd 0.9 at Pfa 1e-6 needs 3.6 dB a pulse, and a 1 square metre target is detected at 26.5 km.
Range goes as the fourth root of RCS: every 12 dB of RCS halves it.

![The 32 by 32 array's echo against angle, face-on and tilted, and the detection range that follows](antenna_rcs/range.png)

Against the 32 by 32 array of the last section, beam at the face's broadside, radar on the platform's normal (and
the worst case within 5 degrees of it):

| Installation | RCS on the normal | Detection range | Worst within 5 deg |
|---|---|---|---|
| face-on, metal face | 22.7 dBsm | 97.8 km | 97.8 km |
| tilted 20 deg, metal face | -25.2 dBsm | 6.2 km | 17.8 km |
| tilted 20 deg, face hidden, Taylor 35 dB | -30.3 dBsm | 4.6 km | 12.5 km |

A ship's radar 25 m up sees an array 20 m up on another ship out to 39 km, its horizon over a 4/3 earth. Face-on
the horizon sets the range. Tilted, the radar has to close to 46 % of it at worst and 16 % on the normal.

## Checkerboards

Cells that reflect with two phases, laid in a checkerboard, cancel each other in the backward direction (ch. 8 and
9). Against a metal plate of the same size the echo is ``|(A1 e^(j phi1) + A2 e^(j phi2)) / 2|^2``.

![The phase window for 10 dB; checkerboards of AMCs against frequency; a polarization-rotating checkerboard](antenna_rcs/checkerboard.png)

* With equal amplitudes, 10 dB needs a phase difference within **180 +- 36.9 degrees** (20 dB within +- 11.5). With
  amplitudes 1 and 0.9 the echo can't fall below -26 dB, with 1 and 0.7 not below -16.5 dB.
* An artificial magnetic conductor (a parallel LC sheet over ground, Sievenpiper's high-impedance surface) reflects
  with phase 0 at resonance and +-180 degrees far from it. One AMC at 10 GHz against metal gives 10 dB only in the
  AMC's own band, 9.21 to 10.87 GHz (17 %). Two AMCs resonant at 7 and 13 GHz (``sqrt(L / C) = eta0 / 2``) keep their
  phase difference near 180 degrees between their resonances: 10 dB from 7.08 to 12.84 GHz (58 %).
* Polarization-rotating cells laid four ways cancel the co-polarized echo to ``1 - PCR`` of the plate's (eq. 8.6):
  10 dB needs a polarization conversion ratio of 90 %, 20 dB 99 %.

## What is simplified

Monostatic only, in one plane; no mutual coupling, so every element sees the same reflections (the book's
assumptions 1 and 2); the structural mode of an array is a flat metal plate by physical optics, so edges and the
element's own structure are not modelled; the phase between structural and antenna modes is a parameter (it depends
on the antenna and on the reference plane); lossless AMCs.

## References

- Y. Liu, Y. Jia and S. Gong, *Antenna Radar Cross Section: Theory and Design*, Springer, 2025.
- J. Albersheim, "A closed-form approximation to Robertson's detection characteristics", *Proc. IEEE* 69(7), 839,
  1981.
- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, ch. 2.
- R. C. Hansen, "Relationships between antennas as scatterers and as radiators", *Proc. IEEE* 77(5), 659-662, 1989.
- R. B. Green, "Scattering from conjugate-matched antennas", *IEEE Trans. Antennas and Propagation* 14(1), 17-21,
  1966.
- E. F. Knott, J. F. Shaeffer and M. T. Tuley, *Radar Cross Section*, 2nd ed., SciTech, 2004.
- D. F. Sievenpiper, L. Zhang, R. F. J. Broas, N. G. Alexopolous and E. Yablonovitch, "High-impedance
  electromagnetic surfaces with a forbidden frequency band", *IEEE Trans. Microwave Theory and Techniques* 47(11),
  2059-2074, 1999.
- M. Paquay, J.-C. Iriarte, I. Ederra, R. Gonzalo and P. de Maagt, "Thin AMC structure for radar cross-section
  reduction", *IEEE Trans. Antennas and Propagation* 55(12), 3630-3638, 2007.
