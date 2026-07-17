# 1D fluid Hall thruster simulation

A 1D finite-difference fluid model of an SPT-100 Hall thruster discharge
channel. It reproduces breathing-mode oscillations and quantifies how the
shape of the radial magnetic field sets their amplitude.

```
pip install -r requirements.txt
python3 hall_thruster_sim.py
```

Runtime is roughly 1 to 2 minutes for the default run (4 simulations, one
per magnetic field profile).
Figures are written to `outputs/`. Dependencies: `numpy`, `scipy`, and
`matplotlib`, listed in `requirements.txt`. A small shim near the imports
lets the code run on both NumPy 1.x (1.24 or newer) and 2.x.

## Command line options

| Option | Effect |
|---|---|
| `--grid N` | grid resolution (default 100) |
| `--convergence` | run the baseline Gaussian case at N=100 and N=200 and print amplitude and frequency for both |
| `--bmax B` | peak magnetic field in tesla (default 0.02) |
| `--vn V` | neutral inlet velocity in m/s (default 200) |

The results below use the defaults. `--bmax 0.015 --vn 300` runs the model
at literature-typical values without editing the source.

## What it does

Solves the coupled neutral-continuity, ion-continuity and ion-momentum
equations along the 25 mm channel (100 grid points, dt = 1 ns), with a
self-consistent electric field, for four magnetic-field profiles. It then:

1. Plots the discharge current `I_d(t)` showing the breathing oscillation.
2. Computes the breathing frequency (peak-counting and FFT) and checks it
   against the 10-30 kHz SPT-100 band, with a console warning if it falls
   outside.
3. Produces a bar chart comparing oscillation amplitude across the four B
   profiles, plus an overlay plot of the profiles themselves.
4. Plots steady-state spatial profiles of `n_i`, `n_n`, `v_i`, `E`, and `B(x)`.

## Results (baseline Gaussian B)

| Quantity | Value |
|---|---|
| Breathing frequency (peak-count, 12 cycles) | ≈ 41 kHz |
| Peak-to-peak current amplitude | ≈ 1.33 A |
| Mean discharge current | ≈ 0.14 A |
| Max CFL | ≈ 0.11 (stable) |

The discharge current shows the classic relaxation-oscillation spike train
of the breathing mode: the plasma density and current build, the ionisation
zone depletes its neutrals, the discharge collapses, neutrals refill, and
the cycle repeats.

Because the waveform is spiky, its spectrum is a harmonic comb and the
single largest FFT bin sits at the second harmonic (≈ 82 kHz), not the
fundamental. The FFT estimate therefore reports the lowest prominent
spectral peak, which agrees with the peak-count estimate at ≈ 41 kHz.

### Magnetic field profile study

| Profile | Amplitude (p-p I_d) | Behaviour |
|---|---|---|
| Downstream-shifted | 1.54 A | Largest oscillation (≈ 84 kHz) |
| Gaussian (baseline) | 1.33 A | Strong oscillation (≈ 41 kHz) |
| Upstream-shifted | 0.11 A | Nearly steady |
| Flat-top | 0.04 A | Breathing suppressed |

A sharp field concentrated toward the channel exit drives the strongest
breathing, and a flat (de-localised) field suppresses it almost entirely.
The breathing instability needs a well-localised ionisation and
acceleration zone, which is exactly what the flat-top profile removes.
This trend is consistent with experimental and higher-fidelity model
observations in the literature.

### Grid convergence (N=200)

Doubling the resolution with `--grid 200` gives:

| Profile | p-p amplitude, N=100 | p-p amplitude, N=200 |
|---|---|---|
| Gaussian (baseline) | 1.33 A | 1.588 A (39.6 kHz) |
| Downstream-shifted | 1.54 A | 1.066 A |
| Upstream-shifted | 0.11 A | 0.234 A |
| Flat-top | 0.038 A | 0.013 A |

The flat-top suppression deepens with resolution, from 0.038 A at N=100 to
0.013 A at N=200. Numerical diffusion weakens on a finer grid, so if it
were the cause of the suppression the amplitude would grow instead. That
rules it out. The baseline and downstream cases swap rank at N=200 (the
baseline rises to 1.588 A at 39.6 kHz while the downstream case falls to
1.066 A), so the ordering within the strongly oscillating pair is not
grid-converged. Only the grouping survives refinement: profiles peaked at
the channel exit oscillate strongly, and the flat profile suppresses the
oscillation.

## Model limitations and validation

This is a reduced fluid model with constant electron temperature and no
electron energy equation. Three results fall short of quantitative SPT-100
fidelity.

1. The breathing frequency of ≈ 41 kHz sits above the 10-30 kHz band, and
   the console prints a `VALIDATION WARNING` for it. The over-prediction is
   a known consequence of the constant-T_e assumption: real thrusters
   sustain a 10-13 mm ionisation zone, giving `f ≈ √(v_i v_n)/(2π L_iz)` of
   roughly 15-25 kHz, but a constant-T_e model cannot hold a wide
   ionisation zone stably without an electron energy equation. The model
   runs stably at 34-41 kHz; pushing lower tips into an anode-side density
   runaway. A genuine in-band result needs a `T_e(x,t)` electron energy
   equation.

2. The mean discharge current is ≈ 0.14 A against ≈ 4-5 A for a real
   SPT-100. The time-average is low because transiently depleted cells
   become highly resistive during each breathing cycle and choke the
   current. This also follows from the constant-T_e closure.

3. The ion density peaks upstream (near 7 mm) rather than at the B-max
   acceleration region (near 20 mm). The electric field and ion
   acceleration are still correct: E peaks at B-max and `v_i` reaches
   about 20 km/s at the exit.

All three limitations share one root cause: constant T_e lets ionisation
occur near the anode, where the neutral density is highest, rather than in
the magnetised high-B region where it physically occurs. The breathing
mechanism and the profile comparison hold up; the absolute numbers are
approximate.

## Modelling choices and closures

Two closures were specified in the implementation.

The electric field uses a resistive closure. The discharge current is
carried by electrons drifting across B against the cross-field resistivity.
With `∂j/∂x = 0`, `j(t) = V_d / ∫ dx/(e n_e μ_⊥)` and `E = j/(e n_e μ_⊥)`.
This guarantees `∫E dx = V_d`, gives `E > 0` everywhere, and peaks E at
B-max. The electron-pressure term of the full drift-diffusion closure was
found to destabilise the cold-ion model and is omitted.

The ionisation source is localised. The bare rate
`ν_iz = α n_e exp(-ε_iz/T_e)` is multiplied by `g(x) = (B/B_max)^0.5` to
confine ionisation to the magnetised-electron region. Without it,
constant-T_e ionisation peaks at the field-free anode and produces an
unphysical ion accumulation that destabilises the scheme.

Tuned parameters: `α = 5×10⁻¹² m³/s`, `ν_m = 10⁷ s⁻¹`, `σ_B = 4 mm`.

The run is integrated to 0.4 ms so the FFT resolves the breathing
frequency; 0.1 ms gives only 3-4 cycles at 41 kHz.

## Output files

| File | Contents |
|---|---|
| `outputs/discharge_current.png` | `I_d(t)`: full trace + settled-window zoom |
| `outputs/fft_spectrum.png` | Current spectrum with breathing fundamental marked |
| `outputs/b_profiles.png` | The four `B(x)` profiles overlaid on one axis |
| `outputs/profile_amplitude_comparison.png` | Amplitude bar chart across 4 B profiles |
| `outputs/steady_state_profiles.png` | `n_i`, `n_n`, `v_i`, `E`, `B(x)` vs axial position |

## Possible extensions

- Add an electron energy equation for `T_e(x,t)` to bring the breathing
  frequency into the 10-30 kHz band and produce realistic discharge current.
- Replace the constant `ν_m` with an anomalous (Bohm-like) transport model.
- Add wall losses and an anode sheath for a complete particle and energy
  balance.
