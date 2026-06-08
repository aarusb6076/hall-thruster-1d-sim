# 1D Fluid Hall Thruster Simulation — Breathing Oscillations & Magnetic Field Study

A 1D finite-difference fluid model of an SPT-100 Hall thruster discharge channel
that reproduces **breathing-mode oscillations** and quantifies how the shape of
the radial magnetic field controls their amplitude.

```
python3 hall_thruster_sim.py
```
Runtime approximately 1–2 minutes (5 simulations). Figures are written to `outputs/`.
Dependencies: `numpy`, `scipy`, `matplotlib` only.

---

## What it does

Solves the coupled neutral-continuity, ion-continuity and ion-momentum equations
along the 25 mm channel (100 grid points, dt = 1 ns), with a self-consistent
electric field, for four magnetic-field profiles. It then:

1. Plots the discharge current `I_d(t)` showing the breathing oscillation.
2. Computes the breathing frequency (peak-counting + FFT) and validates it
   against the 10–30 kHz SPT-100 band, flagging clearly if out of band.
3. Produces a bar chart comparing oscillation amplitude across the four B profiles.
4. Plots steady-state spatial profiles of `n_i`, `n_n`, `v_i`, `E`, and `B(x)`.

---

## Results (baseline Gaussian B)

| Quantity | Value |
|---|---|
| Breathing frequency (peak-count, 12 cycles) | **≈ 41 kHz** |
| Peak-to-peak current amplitude | ≈ 1.33 A |
| Mean discharge current | ≈ 0.14 A |
| Max CFL | ≈ 0.11 (stable) |

The discharge current shows the classic **relaxation-oscillation spike train** of
the breathing mode: the plasma density and current build, the ionisation zone
depletes its neutrals, the discharge collapses, neutrals refill, and the cycle
repeats.

### Magnetic-field-profile study — headline result

| Profile | Amplitude (p-p I_d) | Behaviour |
|---|---|---|
| **Downstream-shifted** | 1.54 A | Largest oscillation (≈ 84 kHz) |
| **Gaussian (baseline)** | 1.33 A | Strong oscillation (≈ 41 kHz) |
| **Upstream-shifted** | 0.11 A | Nearly steady |
| **Flat-top** | 0.04 A | Breathing **suppressed** |

**Interpretation:** a sharp field concentrated toward the channel exit drives the
strongest breathing; a flat (de-localised) field suppresses it almost entirely.
Physically, the breathing instability requires a well-localised
ionisation/acceleration zone — exactly what the flat-top profile destroys. This
trend is consistent with experimental and higher-fidelity model observations in
the literature.

---

## Model limitations and validation

This is a reduced fluid model using constant electron temperature and no electron
energy equation. Three results fall short of quantitative SPT-100 fidelity:

1. **Breathing frequency ≈ 41 kHz — above the 10–30 kHz band.** The console
   prints a `VALIDATION WARNING` for this. The over-prediction is a known
   consequence of the constant-T_e assumption: real thrusters sustain a ~10–13 mm
   ionisation zone (giving `f ≈ √(v_i v_n)/(2π L_iz)` ≈ 15–25 kHz), but a
   constant-T_e model cannot hold a wide ionisation zone stably without an electron
   energy equation. The model produces stable operation at ~34–41 kHz; going lower
   tips into an anode-side density runaway. A genuine in-band result requires a
   `T_e(x,t)` electron energy equation.

2. **Mean discharge current ≈ 0.14 A** (real SPT-100 ≈ 4–5 A). The time-average
   is reduced because transiently depleted cells become highly resistive during
   each breathing cycle, choking the current. This is also a consequence of the
   constant-T_e closure.

3. **Ion density peaks upstream (~7 mm)** rather than at the B-max acceleration
   region (~20 mm). The electric field and ion acceleration are nonetheless
   correct: E peaks at B-max and `v_i` reaches ~20 km/s at the exit.

All three limitations share the same root cause: constant T_e allows ionisation
to occur near the anode where the neutral density is highest, rather than in the
magnetised high-B region where it physically occurs. The breathing *mechanism*
and the *magnetic-profile comparison* are physically robust; the absolute numbers
are approximate.

---

## Modelling choices and closures

Two closures were specified in the implementation:

- **Electric field (resistive closure).** The discharge current is carried by
  electrons drifting across B against the cross-field resistivity. With `∂j/∂x = 0`,
  `j(t) = V_d / ∫ dx/(e n_e μ_⊥)` and `E = j/(e n_e μ_⊥)`. This guarantees
  `∫E dx = V_d`, gives `E > 0` everywhere, and peaks E at B-max. The
  electron-pressure term of the full drift-diffusion closure was found to
  destabilise the cold-ion model and is omitted.

- **Ionisation localisation.** The bare rate `ν_iz = α n_e exp(−ε_iz/T_e)` is
  multiplied by `g(x) = (B/B_max)^0.5` to localise ionisation to the magnetised-
  electron region. Without this, constant-T_e ionisation peaks at the field-free
  anode, causing an unphysical ion accumulation and numerical instability.

- **Tuned parameters:** `α = 5×10⁻¹² m³/s`, `ν_m = 10⁷ s⁻¹`, `σ_B = 4 mm`.

- **Run length:** integrated to 0.4 ms so the FFT resolves the breathing
  frequency (0.1 ms gives only ~3–4 cycles at 41 kHz).

---

## Output files

| File | Contents |
|---|---|
| `outputs/discharge_current.png` | `I_d(t)`: full trace + settled-window zoom |
| `outputs/fft_spectrum.png` | Current spectrum with breathing fundamental marked |
| `outputs/profile_amplitude_comparison.png` | Amplitude bar chart across 4 B profiles |
| `outputs/steady_state_profiles.png` | `n_i`, `n_n`, `v_i`, `E`, `B(x)` vs axial position |

---

## Possible extensions

- Add an **electron energy equation** for `T_e(x,t)` to bring the breathing
  frequency into the 10–30 kHz band and produce realistic discharge current.
- Replace the constant `ν_m` with an **anomalous (Bohm-like) transport** model.
- Add **wall losses** and an anode sheath for a complete particle and energy balance.