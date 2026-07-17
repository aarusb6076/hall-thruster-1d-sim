"""
1D fluid Hall thruster simulation: breathing oscillations and magnetic field study.

Reduced 1D fluid model of an SPT-100 Hall thruster discharge channel.

Solves the coupled neutral-continuity, ion-continuity, and ion-momentum equations
along the 25 mm channel using an explicit upwind finite-difference scheme:

    - Neutral continuity      : dn_n/dt + v_n dn_n/dx = -n_n nu_iz
    - Ion continuity          : dn_i/dt + d(n_i v_i)/dx = +n_n nu_iz
    - Ion momentum            : dv_i/dt + v_i dv_i/dx = (e/m_i) E
    - Ionisation rate         : nu_iz = alpha * n_e * exp(-eps_iz / T_e)
    - Quasi-neutrality        : n_e = n_i
    - E-field closure         : resistive cross-field drift-diffusion with
                                voltage constraint int_0^L E dx = V_d.

Outputs: I_d(t) trace, FFT spectrum, magnetic profile overlay, 4-profile
amplitude bar chart, and steady-state spatial profiles, all written to
outputs/. The console reports the breathing frequency and flags whether it
falls in the 10-30 kHz SPT-100 band.

Dependencies: numpy, scipy, matplotlib only.
"""

import argparse
import os
import time
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")  # headless: write PNGs without a display
import matplotlib.pyplot as plt

# NumPy 2.0 renamed np.trapz to np.trapezoid and removed the old name.
# Use whichever this installation provides.
try:
    trapezoid = np.trapezoid
except AttributeError:  # NumPy < 2.0
    trapezoid = np.trapz

# ----------------------------------------------------------------------------
# Physical constants
# ----------------------------------------------------------------------------
E_CHG = 1.602176634e-19   # elementary charge [C]
M_E = 9.1093837015e-31    # electron mass [kg]

# ----------------------------------------------------------------------------
# SPT-100 parameters
# ----------------------------------------------------------------------------
L = 0.025                 # channel length [m]
N_DEFAULT = 100           # grid points (override with --grid)

DT = 1e-9                 # time step [s]
# The simulation is integrated to 4e-4 s rather than the nominal 1e-4 s so
# that the FFT has sufficient frequency resolution to identify the breathing
# mode. At ~41 kHz, 1e-4 s gives only ~4 cycles; 4e-4 s gives ~16 cycles,
# which is adequate for a reliable spectral estimate.
T_END = 4e-4              # total simulated time [s]
N_STEPS = int(round(T_END / DT))

V_N = 200.0               # neutral inlet velocity [m/s] (override with --vn)
V_D = 300.0               # discharge voltage [V]
M_I = 2.18e-25            # xenon ion mass [kg]
MDOT = 5e-6               # neutral mass flow rate [kg/s] (5 mg/s)
T_E = 20.0                # electron temperature [eV] (constant)
EPS_IZ = 12.1             # Xe ionisation energy [eV]
NU_M = 1.0e7              # electron collision frequency [1/s]
ALPHA = 5.0e-12           # ionisation rate prefactor [m^3/s]

B_MAX = 0.02              # peak magnetic field [T] (override with --bmax)
X0_BASE = 0.020           # baseline Gaussian B peak location [m]
SIGMA_B = 0.004           # Gaussian B width [m]

# Channel cross-sectional area: pi*(R_out^2 - R_in^2)
R_OUT, R_IN = 0.050, 0.035
A_CH = np.pi * (R_OUT**2 - R_IN**2)

# Numerical floors
# Neutral density is allowed to deplete to near-zero; that local quenching of
# ionisation is the heart of the breathing-mode feedback cycle.
N_FLOOR = 1e10            # neutral density floor [m^-3]
N_FLOOR_E = 1e13          # electron density floor used in the E-field closure
N_I_INIT = 1e17           # initial bulk plasma density [m^-3]
# Ion velocity limiter: no ion can exceed the energy equivalent of V_d.
V_I_MAX = 2.0 * np.sqrt(2.0 * E_CHG * V_D / M_I)

# Shortest breathing period the peak counter accepts. It is converted to a
# find_peaks distance in time steps via DT at the call site, so the estimate
# stays correct if DT is ever changed.
MIN_PERIOD_S = 1.5e-6     # [s]

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

PROFILES = ["gaussian", "flat-top", "upstream", "downstream"]
PROFILE_LABELS = {
    "gaussian": "Gaussian (baseline)",
    "flat-top": "Flat-top",
    "upstream": "Upstream-shifted",
    "downstream": "Downstream-shifted",
}


# ----------------------------------------------------------------------------
# Run configuration
# ----------------------------------------------------------------------------
class SimConfig:
    """
    Run-time inputs the CLI can change: grid resolution, peak magnetic field,
    and neutral inlet velocity. The quantities derived from them (cell size,
    node positions, inlet neutral density) live here too, so the simulation
    functions take one object instead of module globals.
    """

    def __init__(self, n=N_DEFAULT, b_max=B_MAX, v_n=V_N):
        self.n = n                        # grid points
        self.dx = L / (n - 1)             # cell size [m]
        self.x = np.linspace(0.0, L, n)   # node positions [m]
        self.b_max = b_max                # peak magnetic field [T]
        self.v_n = v_n                    # neutral inlet velocity [m/s]
        # Derived inlet neutral density: n_n0 = mdot / (m_i v_n A_ch)
        self.n_n0 = MDOT / (M_I * v_n * A_CH)


# ----------------------------------------------------------------------------
# Magnetic field profiles
# ----------------------------------------------------------------------------
def magnetic_field(x, profile, b_max=B_MAX):
    """Radial magnetic field magnitude B(x) [T] for the chosen profile."""
    if profile == "gaussian":
        return b_max * np.exp(-((x - X0_BASE) ** 2) / (2.0 * SIGMA_B ** 2))
    elif profile == "flat-top":
        plateau = b_max * np.ones_like(x)
        ramp_end = 0.010
        ramp = b_max * 0.5 * (1.0 - np.cos(np.pi * x / ramp_end))
        return np.where(x < ramp_end, ramp, plateau)
    elif profile == "upstream":
        return b_max * np.exp(-((x - 0.015) ** 2) / (2.0 * SIGMA_B ** 2))
    elif profile == "downstream":
        return b_max * np.exp(-((x - 0.024) ** 2) / (2.0 * SIGMA_B ** 2))
    else:
        raise ValueError(f"Unknown magnetic profile: {profile}")


def cross_field_mobility(B):
    """Cross-field electron mobility mu_perp [m^2/(V s)]."""
    omega_ce = E_CHG * B / M_E
    mu = (E_CHG / (M_E * NU_M)) / (1.0 + (omega_ce / NU_M) ** 2)
    return mu


def ionisation_gate(B, b_max=B_MAX):
    """
    Spatial weighting function g(x) = (B/B_max)^0.5 that localises the
    ionisation source to the magnetised-electron region near the channel exit.

    In a real Hall thruster, ionisation is produced by energetic electrons
    trapped in the high-B region; it is not uniform along the channel. A
    constant-electron-temperature model cannot reproduce this self-consistently
    because it lacks the electron energy equation needed to localise heating.
    This weighting function encodes the same physical constraint: ionisation is
    strongest where the magnetic field (and therefore electron confinement) is
    strongest. Without it, the constant-T_e rate peaks at the field-free anode
    where neutral density is highest and produces an unphysical ion
    accumulation that destabilises the scheme.
    """
    return np.sqrt(B / b_max)


# ----------------------------------------------------------------------------
# Electric field + discharge current closure
# ----------------------------------------------------------------------------
def compute_E_and_current(n_e, mu, x):
    """
    Resistive cross-field closure for the axial electric field.

    The discharge current density j(t) is uniform in x (displacement current
    neglected) and is determined by the applied voltage constraint
    int_0^L E dx = V_d:

        r(x) = 1 / (e n_e mu_perp)          [local cross-field resistivity]
        j    = V_d / int r dx               [uniform current density]
        E(x) = j r(x)                       [ensures int E dx = V_d exactly]

    This guarantees E > 0 (monotonic ion acceleration toward the exit) and
    peaks E where mu_perp is smallest, which is at the B-maximum, the
    physical acceleration zone. The coupling between j(t) and the evolving
    plasma density n_e(x,t) is what drives the breathing oscillation.

    Note: the full drift-diffusion form includes an electron-pressure term
    (T_e * d/dx ln n_e). This term was found to destabilise the cold-ion
    model by acting as an ion trap, and is therefore omitted here.
    """
    ne = np.maximum(n_e, N_FLOOR_E)
    r = 1.0 / (E_CHG * ne * mu)
    j = V_D / trapezoid(r, x)
    E = j * r
    I_d = j * A_CH
    return E, I_d


# ----------------------------------------------------------------------------
# Time integration
# ----------------------------------------------------------------------------
def run_simulation(profile, cfg, record_fields=False, verbose=True):
    """
    Integrate the fluid equations for one magnetic profile on the grid and
    parameters held in cfg.

    Returns a dict with the I_d(t) history, time array, max CFL, and
    (optionally) time-averaged steady-state spatial fields.
    """
    x, dx, npts = cfg.x, cfg.dx, cfg.n
    v_n, n_n0 = cfg.v_n, cfg.n_n0

    B = magnetic_field(x, profile, cfg.b_max)
    mu = cross_field_mobility(B)
    gate = ionisation_gate(B, cfg.b_max)

    # Initial conditions
    n_n = n_n0 * np.ones(npts)
    n_i = N_I_INIT * (0.3 + np.exp(-((x - X0_BASE) ** 2) / (2.0 * SIGMA_B ** 2)))
    v_i = np.zeros(npts)

    I_hist = np.empty(N_STEPS)
    t_arr = np.arange(N_STEPS) * DT
    max_cfl = 0.0

    # Accumulators for steady-state averaging over the final 15% of the run
    avg_start = int(0.85 * N_STEPS)
    acc = {k: np.zeros(npts) for k in ("n_n", "n_i", "v_i", "E")}
    n_acc = 0

    coef_iz = ALPHA * np.exp(-EPS_IZ / T_E)

    t0 = time.time()
    for step in range(N_STEPS):
        n_e = np.maximum(n_i, N_FLOOR)
        nu_iz = coef_iz * n_e * gate

        E, I_d = compute_E_and_current(n_e, mu, x)
        I_hist[step] = I_d

        # Upwind spatial derivatives
        dnn_dx = np.zeros(npts)
        dnn_dx[1:] = (n_n[1:] - n_n[:-1]) / dx

        F = n_i * v_i
        dF_dx = np.zeros(npts)
        pos = v_i >= 0.0
        dF_dx[1:][pos[1:]] = (F[1:] - F[:-1])[pos[1:]] / dx
        dF_dx[:-1][~pos[:-1]] = (F[1:] - F[:-1])[~pos[:-1]] / dx

        dvi_dx = np.zeros(npts)
        dvi_dx[1:][pos[1:]] = (v_i[1:] - v_i[:-1])[pos[1:]] / dx
        dvi_dx[:-1][~pos[:-1]] = (v_i[1:] - v_i[:-1])[~pos[:-1]] / dx

        # Forward Euler updates
        n_n_new = n_n + DT * (-v_n * dnn_dx - n_n * nu_iz)
        n_i_new = n_i + DT * (-dF_dx + n_n * nu_iz)
        v_i_new = v_i + DT * (-v_i * dvi_dx + (E_CHG / M_I) * E)

        # Boundary conditions
        n_n_new[0] = n_n0
        n_n_new[-1] = n_n_new[-2]
        n_i_new[0] = n_i_new[1]
        n_i_new[-1] = n_i_new[-2]
        v_i_new[0] = 0.0
        v_i_new[-1] = v_i_new[-2]

        n_n = np.maximum(n_n_new, N_FLOOR)
        n_i = np.maximum(n_i_new, N_FLOOR)
        v_i = np.clip(v_i_new, -V_I_MAX, V_I_MAX)

        cfl = np.max(np.abs(v_i)) * DT / dx
        if cfl > max_cfl:
            max_cfl = cfl

        if step >= avg_start:
            acc["n_n"] += n_n
            acc["n_i"] += n_i
            acc["v_i"] += v_i
            acc["E"] += E
            n_acc += 1

        if verbose and (step % 80000 == 0):
            print(f"    [{profile:11s}] step {step:6d}/{N_STEPS}  "
                  f"I_d={I_d:7.3f} A  CFL={cfl:5.3f}")

    runtime = time.time() - t0
    if verbose:
        print(f"    [{profile:11s}] done in {runtime:.1f} s, max CFL={max_cfl:.3f}")

    result = {
        "profile": profile,
        "t": t_arr,
        "I": I_hist,
        "max_cfl": max_cfl,
        "B": B,
        "x": x,
    }
    if record_fields:
        for k in acc:
            result[k] = acc[k] / max(n_acc, 1)
    return result


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def analyse_fft(t, I, transient_frac=0.3):
    """
    FFT of the discharge current over the post-transient window.

    The breathing waveform is a spiky relaxation oscillation, so its spectrum
    is a harmonic comb in which the second harmonic can carry more power than
    the fundamental. A bare argmax over the spectrum would then report twice
    the breathing frequency. Instead, locate the prominent spectral peaks and
    report the lowest-frequency one; fall back to argmax if no peak clears
    the prominence threshold.

    Returns (fundamental_freq_Hz, freqs, amplitude_spectrum).
    """
    i0 = int(transient_frac * len(I))
    sig = I[i0:]
    sig = sig - np.mean(sig)
    n = len(sig)
    window = np.hanning(n)
    spectrum = np.abs(rfft(sig * window))
    freqs = rfftfreq(n, DT)

    if len(spectrum) > 1:
        peaks, _ = find_peaks(spectrum, prominence=0.1 * np.max(spectrum))
        if len(peaks) > 0:
            k = int(peaks[0])  # lowest-frequency prominent peak = fundamental
        else:
            k = 1 + int(np.argmax(spectrum[1:]))
        f_dom = freqs[k]
    else:
        f_dom = 0.0
    return f_dom, freqs, spectrum


def peak_count_frequency(I, transient_frac=0.3):
    """
    Breathing frequency from the mean spacing of current peaks. A steadier
    estimate than the FFT when only a modest number of cycles is available.
    """
    i0 = int(transient_frac * len(I))
    seg = I[i0:]
    prom = max(np.std(seg) * 0.4, 0.02)
    # Minimum peak spacing in time steps, from the physical minimum period.
    min_dist = max(1, int(round(MIN_PERIOD_S / DT)))
    peaks, _ = find_peaks(seg, prominence=prom, distance=min_dist)
    if len(peaks) > 1:
        return 1.0 / (np.mean(np.diff(peaks)) * DT), len(peaks)
    return 0.0, len(peaks)


def oscillation_amplitude(I, transient_frac=0.3):
    """Peak-to-peak, std-dev and mean of I_d over the post-transient window."""
    i0 = int(transient_frac * len(I))
    seg = I[i0:]
    return np.ptp(seg), np.std(seg), np.mean(seg)


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def plot_discharge_current(res):
    """Two-panel: full trace (with startup transient) and a settled zoom."""
    t_ms = res["t"] * 1e3
    I = res["I"]
    i0 = int(0.4 * len(I))
    seg = I[i0:]
    mean = np.mean(seg)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

    ax1.plot(t_ms, I, lw=0.7, color="tab:blue")
    ax1.set_ylabel("$I_d$ [A]")
    ax1.set_title("Discharge current: full trace (incl. ignition transient)")
    ax1.grid(alpha=0.3)

    ax2.plot(t_ms[i0:], seg, lw=0.9, color="tab:blue")
    ax2.axhline(mean, color="k", ls="--", lw=0.8, label=f"mean = {mean:.3f} A")
    pad = max(np.ptp(seg) * 0.1, 0.02)
    ax2.set_ylim(seg.min() - pad, seg.max() + pad)
    ax2.set_xlabel("Time [ms]")
    ax2.set_ylabel("$I_d$ [A]")
    ax2.set_title("Breathing oscillation: settled window (zoom)")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    fig.suptitle("Hall thruster breathing oscillation: baseline Gaussian B",
                 fontsize=13)
    fig.tight_layout()
    path = os.path.join(OUTDIR, "discharge_current.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_fft(freqs, spectrum, f_fund):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    mask = freqs < 120e3
    ax.plot(freqs[mask] / 1e3, spectrum[mask], color="tab:red")
    ax.axvspan(10, 30, color="green", alpha=0.12, label="SPT-100 band (10-30 kHz)")
    ax.axvline(f_fund / 1e3, color="k", ls="--", lw=1,
               label=f"breathing fundamental = {f_fund/1e3:.1f} kHz")
    ax.set_xlabel("Frequency [kHz]")
    ax.set_ylabel("Amplitude [arb.]")
    ax.set_title("Discharge current spectrum (FFT)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUTDIR, "fft_spectrum.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_amplitude_comparison(summary):
    profiles = [s["profile"] for s in summary]
    labels = [PROFILE_LABELS[p] for p in profiles]
    ptp = [s["ptp"] for s in summary]
    freqs = [s["f"] / 1e3 for s in summary]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]
    bars = ax.bar(labels, ptp, color=colors)
    ax.set_ylabel("Oscillation amplitude (peak-to-peak $I_d$) [A]")
    ax.set_title("Breathing oscillation amplitude vs. magnetic field profile")
    ax.grid(axis="y", alpha=0.3)
    for b, f in zip(bars, freqs):
        tag = f"{f:.1f} kHz" if f > 0 else "steady\n(no breathing)"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                tag, ha="center", va="bottom", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    path = os.path.join(OUTDIR, "profile_amplitude_comparison.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_b_profiles(cfg):
    """Overlay of the four magnetic_field() profiles on one axis."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]
    for p, c in zip(PROFILES, colors):
        B = magnetic_field(cfg.x, p, cfg.b_max)
        ax.plot(cfg.x * 1e3, B * 1e3, color=c, lw=1.8, label=PROFILE_LABELS[p])
    ax.set_xlabel("Axial position [mm]")
    ax.set_ylabel("$B$ [mT]")
    ax.set_title("Magnetic field profiles")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUTDIR, "b_profiles.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_steady_state(res):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    xmm = res["x"] * 1e3

    axes[0, 0].plot(xmm, res["n_i"], color="tab:blue")
    axes[0, 0].set_title("Ion density $n_i$")
    axes[0, 0].set_ylabel("[m$^{-3}$]")

    axes[0, 1].plot(xmm, res["n_n"], color="tab:orange")
    axes[0, 1].set_title("Neutral density $n_n$")
    axes[0, 1].set_ylabel("[m$^{-3}$]")

    axes[0, 2].plot(xmm, res["v_i"] / 1e3, color="tab:green")
    axes[0, 2].set_title("Ion velocity $v_i$")
    axes[0, 2].set_ylabel("[km/s]")

    axes[1, 0].plot(xmm, res["E"] / 1e3, color="tab:red")
    axes[1, 0].set_title("Electric field $E$")
    axes[1, 0].set_ylabel("[kV/m]")

    axes[1, 1].plot(xmm, res["B"] * 1e3, color="tab:purple")
    axes[1, 1].set_title("Magnetic field $B(x)$")
    axes[1, 1].set_ylabel("[mT]")

    axes[1, 2].axis("off")
    axes[1, 2].text(0.05, 0.5,
                    "Steady-state spatial profiles\n(time-averaged over the\n"
                    "final 15% of the run)\n\nBaseline Gaussian B profile",
                    fontsize=11, va="center")

    for ax in axes.flat[:5]:
        ax.set_xlabel("Axial position [mm]")
        ax.grid(alpha=0.3)

    fig.suptitle("Steady-state axial profiles: baseline Gaussian B", fontsize=13)
    fig.tight_layout()
    path = os.path.join(OUTDIR, "steady_state_profiles.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# Command line interface and main driver
# ----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="1D fluid simulation of an SPT-100 Hall thruster: "
                    "breathing oscillations and a magnetic field profile "
                    "comparison.")
    parser.add_argument("--grid", type=int, default=N_DEFAULT, metavar="N",
                        help="number of grid points (default 100)")
    parser.add_argument("--convergence", action="store_true",
                        help="run the baseline Gaussian case at N=100 and "
                             "N=200 and print amplitude and frequency for both")
    parser.add_argument("--bmax", type=float, default=B_MAX, metavar="B",
                        help="peak magnetic field in tesla (default 0.02)")
    parser.add_argument("--vn", type=float, default=V_N, metavar="V",
                        help="neutral inlet velocity in m/s (default 200)")
    return parser.parse_args()


def run_convergence(b_max=B_MAX, v_n=V_N):
    """
    Grid convergence check: run the baseline Gaussian case at N=100 and
    N=200 and print the oscillation amplitude and breathing frequency for
    both grids.
    """
    print("=" * 70)
    print(" GRID CONVERGENCE CHECK: baseline Gaussian B at N=100 and N=200")
    print("=" * 70)
    rows = []
    for n in (100, 200):
        print(f" Running baseline Gaussian at N={n} ...")
        cfg = SimConfig(n=n, b_max=b_max, v_n=v_n)
        res = run_simulation("gaussian", cfg, record_fields=False)
        f_fft, _, _ = analyse_fft(res["t"], res["I"])
        f_pk, n_pk = peak_count_frequency(res["I"])
        ptp, std, mean = oscillation_amplitude(res["I"])
        rows.append((n, ptp, f_pk, f_fft, mean, n_pk))
    print("-" * 70)
    print(" CONVERGENCE RESULTS (baseline Gaussian B):")
    for n, ptp, f_pk, f_fft, mean, n_pk in rows:
        print(f"   N={n:3d}: ptp={ptp:6.3f} A  f_peaks={f_pk/1e3:5.1f} kHz  "
              f"f_fft={f_fft/1e3:5.1f} kHz  mean={mean:6.3f} A  "
              f"({n_pk} cycles counted)")
    print("=" * 70)
    print(" DONE.")


def main():
    args = parse_args()
    if args.convergence:
        run_convergence(b_max=args.bmax, v_n=args.vn)
        return

    cfg = SimConfig(n=args.grid, b_max=args.bmax, v_n=args.vn)

    os.makedirs(OUTDIR, exist_ok=True)
    print("=" * 70)
    print(" 1D FLUID HALL THRUSTER SIMULATION: SPT-100")
    print("=" * 70)
    print(f"  Grid: {cfg.n} points, dx={cfg.dx*1e3:.3f} mm, dt={DT:.1e} s, "
          f"{N_STEPS} steps ({T_END*1e3:.2f} ms)")
    print(f"  Inlet neutral density n_n0 = {cfg.n_n0:.3e} m^-3")
    print(f"  Channel area A_ch = {A_CH*1e4:.2f} cm^2")
    print(f"  Tuning: alpha={ALPHA:.2e} m^3/s, nu_m={NU_M:.2e} 1/s")
    print(f"  Closure: resistive E-field; ionisation B-localised g=(B/Bmax)^0.5")
    print("-" * 70)

    print(" Running baseline (Gaussian) + recording steady-state fields...")
    base = run_simulation("gaussian", cfg, record_fields=True)
    f_dom, freqs, spectrum = analyse_fft(base["t"], base["I"])
    f_pk, n_pk = peak_count_frequency(base["I"])
    ptp, std, mean = oscillation_amplitude(base["I"])

    print("-" * 70)
    print(" BASELINE RESULTS (Gaussian B):")
    print(f"   Breathing frequency (FFT)    : {f_dom/1e3:7.2f} kHz")
    print(f"   Breathing frequency (peaks)  : {f_pk/1e3:7.2f} kHz  "
          f"({n_pk} cycles counted)")
    print(f"   Mean discharge current       : {mean:7.3f} A")
    print(f"   Peak-to-peak amplitude       : {ptp:7.3f} A")
    print(f"   Std-dev amplitude            : {std:7.3f} A")
    print(f"   Max CFL                      : {base['max_cfl']:7.3f}")
    f_val = f_pk if f_pk > 0 else f_dom
    if 10e3 <= f_val <= 30e3:
        print(f"   VALIDATION: PASS  ({f_val/1e3:.1f} kHz within SPT-100 band 10-30 kHz)")
    else:
        print(f"   *** VALIDATION WARNING: breathing frequency {f_val/1e3:.1f} "
              f"kHz is OUTSIDE the SPT-100 band (10-30 kHz). ***")
        if f_val > 30e3:
            print(f"       Over-prediction is a known consequence of the "
                  f"constant-T_e assumption; see README.")
    print("-" * 70)

    print(" Running 4-profile sweep for amplitude comparison...")
    summary = []
    for p in PROFILES:
        if p == "gaussian":
            res = base
        else:
            res = run_simulation(p, cfg, record_fields=False)
        f_p, _ = peak_count_frequency(res["I"])
        ptp_p, std_p, mean_p = oscillation_amplitude(res["I"])
        summary.append({"profile": p, "f": f_p, "ptp": ptp_p,
                        "std": std_p, "mean": mean_p})
        print(f"   {PROFILE_LABELS[p]:22s}: f={f_p/1e3:5.1f} kHz  "
              f"ptp={ptp_p:6.3f} A  std={std_p:6.3f} A  mean={mean_p:6.3f} A")
    print("-" * 70)

    print(" Writing figures to outputs/ ...")
    p1 = plot_discharge_current(base)
    p2 = plot_fft(freqs, spectrum, f_val)
    p3 = plot_amplitude_comparison(summary)
    p4 = plot_steady_state(base)
    p5 = plot_b_profiles(cfg)
    for p in (p1, p2, p3, p4, p5):
        print(f"   wrote {os.path.relpath(p, os.path.dirname(OUTDIR))}")

    ranked = sorted(summary, key=lambda s: s["ptp"], reverse=True)
    print("-" * 70)
    print(" AMPLITUDE RANKING (largest breathing oscillation first):")
    for i, s in enumerate(ranked, 1):
        print(f"   {i}. {PROFILE_LABELS[s['profile']]:22s} "
              f"ptp={s['ptp']:6.3f} A  ({s['f']/1e3:.1f} kHz)")
    print("=" * 70)
    print(" DONE.")


if __name__ == "__main__":
    main()
