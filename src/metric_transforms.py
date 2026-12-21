#!/usr/bin/env python3
"""
Layers 0-2 Numerical Module: Multi-Scale Metric & Time Transformation Chain
===========================================================================
FNC/CFC (Local Proper Time) <-> GCRS/BCRS (TCG/TCB/TDB) <-> CMB/FLRW (Cosmic Time)

Author: Mehmet Cem Ates
Date: December 21, 2026

Usage:
    pip install numpy matplotlib
    python3 src/metric_transforms.py
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_REPO_ROOT, "data")
_FIG_DIR = os.path.join(_REPO_ROOT, "figures")
os.makedirs(_DATA_DIR, exist_ok=True)
os.makedirs(_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.alpha": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
})

_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def log_unicode_fmt(val, _pos):
    if val <= 0:
        return ""
    exp = int(round(np.log10(val)))
    if np.isclose(val, 10.0 ** exp, rtol=1e-3):
        return "10" + str(exp).translate(_SUP)
    return ""


# ==============================================================================
# 1. PHYSICAL & ASTRONOMICAL CONSTANTS (IAU 2000, Park et al. DE440, Planck/PDG)
# ==============================================================================
C_LIGHT = 299792458.0              # m/s (exact SI definition)
G_EARTH = 9.80665                  # m/s^2 (standard gravity)
AU_M = 1.495978707e11              # m (IAU 2012)
PC_M = 3.085677581491367e16        # m
MPC_M = 1.0e6 * PC_M               # m
YR_SEC = 365.25 * 86400.0          # Julian year (s)
GYR_SEC = 1.0e9 * YR_SEC           # Gigayear (s)

# IAU 2000 Timescale Conversion Constants (Soffel et al. 2003, Park et al. 2021)
L_G = 6.969290134e-10              # TT = (1 - L_G) * TCG  (21.993 ms/yr)
L_C = 1.48082686741e-8             # <TCG/TCB> = 1 - L_C   (467.313 ms/yr)
L_B = 1.55051976772e-8             # TDB = (1 - L_B)*TCB + TDB_0 (489.307 ms/yr)
TDB_0 = -65.5e-6                   # s
E_EARTH = 0.0167086                # Earth orbital eccentricity
AMP_ANNUAL_S = 1.658e-3            # TCB-TCG annual periodic amplitude (~1.66 ms)

# Cosmological Parameters (Planck / FLRW & CMB)
H0_KMS_MPC = 67.4                  # km / s / Mpc
H0_SI = (H0_KMS_MPC * 1000.0) / MPC_M
OMEGA_M = 0.315
OMEGA_L = 0.685
OMEGA_R = 9.2e-5
T_CMB_0 = 2.72548                  # K (Fixsen 2009 / PDG)

# Kinematic Velocities & Cosmic Dipole Anomaly Factors
V_SUN_CMB = 369.82e3               # m/s (Planck CMB dipole)
V_LG_CMB = 627.0e3                 # m/s (Local Group - CMB, +/- 22 km/s)
DIPOLE_FACTORS = {
    "CMB Kinematic (370 km/s)": 1.0,
    "CatWISE Quasars (~2.2x)": 2.2,
    "NVSS+RACS Radio (~3.67x)": 3.67,
    "Radio Flux-Weighted (~4.33x)": 4.33,
}


# ==============================================================================
# 2. LAYER 0: LOCAL PROPER TIME & FNC / CFC TIDAL CURVATURE
# ==============================================================================
def fnc_cosmological_shift(r_meters, h0=H0_SI, q0=-0.5275):
    """
    Clock-rate deviation at spatial distance r in Fermi Normal Coordinates (FNC)
    of a comoving FLRW observer: g_00^F = -1 - R_{0l0m}^F x^l x^m,
    with R_{0l0m}^F = -(a_ddot/a) delta_{lm} = q0 H_0^2 delta_{lm}.
    """
    a_ddot_over_a = -q0 * (h0 ** 2)
    delta_g00 = -a_ddot_over_a * (r_meters / C_LIGHT) ** 2
    return 0.5 * abs(delta_g00)


def gravitational_redshift_earth(dh_meters):
    """Fractional gravitational frequency shift for elevation difference dh on Earth."""
    return (G_EARTH * dh_meters) / (C_LIGHT ** 2)


# ==============================================================================
# 3. LAYER 1: GCRS <-> BCRS (TCG / TT / TCB / TDB)
# ==============================================================================
def iau_cumulative_drift(years):
    """Secular cumulative offset between IAU 2000 timescales (seconds)."""
    t_sec = years * YR_SEC
    return {
        "TCG - TT": L_G * t_sec,
        "TCB - TCG (secular)": L_C * t_sec,
        "TCB - TDB (secular)": L_B * t_sec,
    }


# ==============================================================================
# 4. LAYER 2: LORENTZ BOOST, FLRW COSMIC TIME & DIPOLE ANOMALY
# ==============================================================================
def lorentz_rate_shift(v_ms):
    """Isotropic special-relativistic time dilation shift due to peculiar velocity: 1 - gamma^-1."""
    beta = v_ms / C_LIGHT
    gamma_inv = np.sqrt(1.0 - beta ** 2)
    return 1.0 - gamma_inv, beta


def doppler_shift_ppm(v_ms, cos_theta):
    """Line-of-sight relativistic Doppler frequency shift Delta_nu / nu (ppm)."""
    beta = v_ms / C_LIGHT
    gamma = 1.0 / np.sqrt(1.0 - beta ** 2)
    return (1.0 / (gamma * (1.0 - beta * cos_theta)) - 1.0) * 1e6


def flrw_E(a):
    """Dimensionless Hubble parameter E(a) = H(a)/H_0 including radiation density Omega_r."""
    return np.sqrt(OMEGA_R * a ** (-4) + OMEGA_M * a ** (-3) + OMEGA_L)


def integrate_flrw_times(z_grid):
    """Integrate cosmic time t(z), conformal time eta(z), lookback time, and T_CMB(z) in flat LambdaCDM."""
    n_grid = 20000
    a_grid = np.geomspace(1.0e-7, 1.0, n_grid)
    E_vals = flrw_E(a_grid)

    integrand_t = 1.0 / (H0_SI * a_grid * E_vals)
    integrand_eta = 1.0 / (H0_SI * (a_grid ** 2) * E_vals)

    da = np.diff(a_grid)
    t_cum = np.concatenate([[0.0], np.cumsum(0.5 * (integrand_t[:-1] + integrand_t[1:]) * da)])
    eta_cum = np.concatenate([[0.0], np.cumsum(0.5 * (integrand_eta[:-1] + integrand_eta[1:]) * da)])

    t_0_gyr = t_cum[-1] / GYR_SEC
    a_target = 1.0 / (1.0 + z_grid)
    t_z = np.interp(a_target, a_grid, t_cum) / GYR_SEC
    eta_z = np.interp(a_target, a_grid, eta_cum) / GYR_SEC
    t_lookback = t_0_gyr - t_z
    T_cmb_z = T_CMB_0 * (1.0 + z_grid)
    return t_0_gyr, eta_cum[-1] / GYR_SEC, t_z, eta_z, t_lookback, T_cmb_z


def run_transforms(data_dir: str = _DATA_DIR, fig_dir: str = _FIG_DIR):
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    z_samples = np.array([0.0, 0.1, 0.5, 1.0, 2.0, 6.0, 10.0, 1090.0])
    t0_gyr, eta0_gyr, tz, etaz, tlb, Tcmbz = integrate_flrw_times(z_samples)

    print("=== LAYER 0: LOCAL PROPER TIME & FNC TIDAL SHIFTS ===")
    print(f"Geoid 1 cm elevation difference      : df/f = {gravitational_redshift_earth(0.01):.3e}")
    print(f"FNC cosmological tide (r = 1 AU)     : df/f = {fnc_cosmological_shift(AU_M):.3e}")
    print(f"FNC cosmological tide (r = 1 kpc)    : df/f = {fnc_cosmological_shift(1e3*PC_M):.3e}")
    print(f"FNC cosmological tide (r = 100 Mpc)  : df/f = {fnc_cosmological_shift(100*MPC_M):.3e} (CFC required!)")

    print("\n=== LAYER 1: IAU 2000 SOLAR SYSTEM SCALES (100 YR) ===")
    for k, v in iau_cumulative_drift(100.0).items():
        print(f"{k:22s}: {v:.6f} s/cy  (df/f = {v/(100*YR_SEC):.6e})")
    print(f"TCB-TCG annual periodic amplitude    : +/- {AMP_ANNUAL_S*1e3:.3f} ms")

    print("\n=== LAYER 2: CMB BOOST & DIPOLE ANOMALY UNCERTAINTY ===")
    for label, fac in DIPOLE_FACTORS.items():
        v = V_SUN_CMB * fac
        rate, beta = lorentz_rate_shift(v)
        print(f"{label:28s}: v={v/1e3:7.1f} km/s | beta={beta:.4e} | df/f={rate:.3e} | {rate*YR_SEC:6.1f} s/yr")
    rate_lg, _ = lorentz_rate_shift(V_LG_CMB)
    print(f"{'Local Group - CMB':28s}: v={V_LG_CMB/1e3:7.1f} km/s | df/f={rate_lg:.3e} | {rate_lg*YR_SEC:6.1f} s/yr")

    print(f"\n=== LAYER 2: FLRW COSMIC TIME & CMB TEMPERATURE ANCHOR (t0={t0_gyr:.4f} Gyr) ===")
    for i, z in enumerate(z_samples):
        print(f"z={z:6.1f} | t(z)={tz[i]:7.4f} Gyr | eta(z)={etaz[i]:7.4f} Gyr | t_L={tlb[i]:7.4f} Gyr | 1+z={1+z:6.1f} | T_CMB={Tcmbz[i]:8.3f} K")

    csv_rows = [
        ("Layer 0", "Geoid 1 cm elevation difference", f"{gravitational_redshift_earth(0.01):.3e}", f"{gravitational_redshift_earth(0.01)*YR_SEC*1e9:.4f} ns/yr"),
        ("Layer 0", "FNC cosmological tide (1 kpc)", f"{fnc_cosmological_shift(1e3*PC_M):.3e}", f"{fnc_cosmological_shift(1e3*PC_M)*YR_SEC*1e9:.2f} ns/yr"),
        ("Layer 0", "FNC breakdown (100 Mpc, CFC req.)", f"{fnc_cosmological_shift(100*MPC_M):.3e}", f"{fnc_cosmological_shift(100*MPC_M)*YR_SEC:.1f} s/yr"),
        ("Layer 1", "TT(PSR) 38-MSP network (10 yr floor)", "1.922e-16", "6.07 ns/yr"),
        ("Layer 1", "TCG - TT (L_G)", f"{L_G:.6e}", f"{L_G*YR_SEC*1e3:.3f} ms/yr"),
        ("Layer 1", "TCB - TCG (L_C)", f"{L_C:.6e}", f"{L_C*YR_SEC*1e3:.3f} ms/yr"),
        ("Layer 1", "TCB - TDB (L_B)", f"{L_B:.6e}", f"{L_B*YR_SEC*1e3:.3f} ms/yr"),
        ("Layer 2", "Sun - CMB Lorentz Boost (370 km/s)", f"{lorentz_rate_shift(V_SUN_CMB)[0]:.3e}", f"{lorentz_rate_shift(V_SUN_CMB)[0]*YR_SEC:.2f} s/yr"),
        ("Layer 2", "Local Group - CMB Boost (627 km/s)", f"{rate_lg:.3e}", f"{rate_lg*YR_SEC:.2f} s/yr"),
        ("Layer 2", "Dipole Anomaly (NVSS+RACS 3.67x)", f"{lorentz_rate_shift(V_SUN_CMB*3.67)[0]:.3e}", f"{lorentz_rate_shift(V_SUN_CMB*3.67)[0]*YR_SEC:.1f} s/yr"),
        ("Layer 2", "Dipole Anomaly (Flux-Weighted 4.33x)", f"{lorentz_rate_shift(V_SUN_CMB*4.33)[0]:.3e}", f"{lorentz_rate_shift(V_SUN_CMB*4.33)[0]*YR_SEC:.1f} s/yr"),
    ]
    csv_path = os.path.join(data_dir, "layer0_2_transform_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Layer", "Effect / Transformation", "Fractional Clock Shift (df/f)", "Annual Cumulative Offset"])
        w.writerows(csv_rows)

    # Plot 1: Multi-scale clock hierarchy
    labels = [
        "Geoid 1 cm elevation\n(Layer 0)",
        "FNC tide @ 1 kpc\n(Layer 0)",
        "38-MSP TT(PSR) floor\n(Layer 1)",
        "TCG − TT ($L_G$)\n(Layer 1)",
        "TCB − TCG ($L_C$)\n(Layer 1)",
        "FNC breakdown @ 100 Mpc\n(Layer 0 → CFC req.)",
        "Sun−CMB Boost\n(Layer 2)",
        "Local Group−CMB\n(Layer 2)",
        "Dipole Anomaly (3.67×)\n(Layer 2 uncertainty)",
    ]
    vals = [
        gravitational_redshift_earth(0.01),
        fnc_cosmological_shift(1e3 * PC_M),
        1.922e-16,
        L_G,
        L_C,
        fnc_cosmological_shift(100 * MPC_M),
        lorentz_rate_shift(V_SUN_CMB)[0],
        rate_lg,
        lorentz_rate_shift(V_SUN_CMB * 3.67)[0],
    ]
    layer_colors = [
        "#56b4e9", "#56b4e9", "#009e73", "#0072b2", "#0072b2",
        "#e69f00", "#d55e00", "#d55e00", "#cc79a7"
    ]

    fig1, ax = plt.subplots(figsize=(11.0, 6.2))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=layer_colors, height=0.62, edgecolor="none")
    ax.set_xscale("log")
    ax.set_xlim(1e-20, 2e-1)
    ax.set_xticks([1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3])
    ax.xaxis.set_major_formatter(FuncFormatter(log_unicode_fmt))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda _v, _p: ""))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Fractional Clock Rate Shift |Δf / f| (log scale)")
    ax.grid(axis="y", visible=False)

    for bar, val in zip(bars, vals):
        sec_yr = val * YR_SEC
        if sec_yr >= 1.0:
            unit_str = f"{sec_yr:.1f} s/yr"
        elif sec_yr >= 1e-3:
            unit_str = f"{sec_yr*1e3:.1f} ms/yr"
        elif sec_yr >= 1e-9:
            unit_str = f"{sec_yr*1e9:.1f} ns/yr"
        else:
            unit_str = f"{sec_yr*1e12:.2f} ps/yr"
        ax.text(val * 1.45, bar.get_y() + bar.get_height() / 2,
                f"{val:.2e} ({unit_str})", va="center", fontsize=8.8, color="#222222")

    fig1.suptitle(
        "Cosmological Boost and Dipole Anomaly Exceed Local Clock Budgets by 10¹⁰×",
        fontsize=12.5, fontweight="bold", x=0.02, y=0.98, ha="left", color="#222222"
    )
    fig1.text(
        0.02, 0.925,
        "Relativistic clock rate deviations |Δf/f| and annual cumulative offsets across Layers 0–2 (amber: FNC horizon breakdown)",
        fontsize=9.5, color="#555555"
    )
    fig1.text(
        0.02, 0.012,
        "Source: Soffel et al. (2003), Park et al. (2021), Mashhoon (2026), Planck & NVSS/RACS",
        fontsize=8, style="italic", color="#666666"
    )
    fig1.tight_layout(rect=[0.0, 0.04, 1.0, 0.90])
    fig1.savefig(os.path.join(fig_dir, "metric_clock_hierarchy.png"), dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # Plot 2: FLRW Cosmic Time & Directional Doppler / Dipole Anomaly Band
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6))

    z_curve = np.geomspace(0.01, 1100.0, 400)
    _, _, t_c, eta_c, _, _ = integrate_flrw_times(z_curve)
    t_rec_gyr = tz[-1]
    T_rec_k = Tcmbz[-1]

    ax1.plot(z_curve, t_c, color="#0072b2", lw=2.3, label="Cosmic time $t(z)$")
    ax1.plot(z_curve, eta_c, color="#009e73", lw=2.0, ls="--", label="Conformal time $\\eta(z)$")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([0.01, 0.1, 1, 10, 100, 1000])
    ax1.xaxis.set_major_formatter(FuncFormatter(log_unicode_fmt))
    ax1.xaxis.set_minor_formatter(FuncFormatter(lambda _v, _p: ""))
    ax1.set_yticks([1e-3, 1e-2, 1e-1, 1, 10])
    ax1.yaxis.set_major_formatter(FuncFormatter(log_unicode_fmt))
    ax1.yaxis.set_minor_formatter(FuncFormatter(lambda _v, _p: ""))
    ax1.set_xlabel("Cosmological Redshift ($z$)")
    ax1.set_ylabel("Age of Universe / Time (Gyr)")
    ax1.set_xlim(0.01, 2200)
    ax1.set_ylim(1e-4, 80)

    ax1.scatter([1090.0], [t_rec_gyr], color="#d55e00", zorder=5, s=48)
    ax1.annotate(
        f"Recombination ($z \\approx 1090$)\n$T_{{\\mathrm{{CMB}}}} \\approx {T_rec_k:.0f}$ K, $t \\approx {t_rec_gyr*1e6:.0f}$ kyr",
        xy=(1090.0, t_rec_gyr),
        xytext=(0.15, 3.2e-4),
        arrowprops=dict(arrowstyle="->", color="#d55e00", lw=1.1, connectionstyle="arc3,rad=0.08"),
        fontsize=8.5,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#e0e0e0", alpha=0.92),
    )
    ax1.legend(loc="upper right", frameon=False, fontsize=9)
    ax1.set_title("FLRW Cosmic and Conformal Time ($t_0 \\approx 13.79$ Gyr)", fontsize=10.5, loc="left")

    theta_deg = np.linspace(0, 180, 300)
    cos_th = np.cos(np.deg2rad(theta_deg))

    y_cmb = doppler_shift_ppm(V_SUN_CMB, cos_th)
    y_cat = doppler_shift_ppm(V_SUN_CMB * 2.2, cos_th)
    y_rad = doppler_shift_ppm(V_SUN_CMB * 3.67, cos_th)

    ax2.plot(theta_deg, y_cmb, color="#0072b2", lw=2.4, label="CMB Kinematic (370 km/s)")
    ax2.plot(theta_deg, y_cat, color="#e69f00", lw=2.0, ls="--", label="CatWISE Dipole (~2.2×)")
    ax2.plot(theta_deg, y_rad, color="#d55e00", lw=2.0, ls=":", label="NVSS+RACS Dipole (~3.67×)")
    ax2.fill_between(theta_deg, y_cmb, y_rad, color="#d55e00", alpha=0.14,
                     label="Dipole Anomaly Frame Band")
    ax2.axhline(0, color="#8a8a8a", lw=1.0, ls="-")
    ax2.set_xlabel("Angle to Dipole Apex $\\theta$ (deg)")
    ax2.set_ylabel("Line-of-Sight Doppler Shift $\\Delta\\nu / \\nu$ (ppm)")
    ax2.set_xlim(0, 180)
    ax2.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax2.set_title("Directional Kinematic Doppler Shift vs. Matter Dipole", fontsize=10.5, loc="left")

    fig2.suptitle(
        "FLRW Cosmic Time Axis and Directional Doppler Band Under the Cosmic Dipole Anomaly",
        fontsize=12.5, fontweight="bold", x=0.02, y=0.98, ha="left", color="#222222"
    )
    fig2.text(
        0.02, 0.012,
        "Source: Planck (T₀ = 2.72548 K, Ωᵣ = 9.2×10⁻⁵), CatWISE2020, NVSS+RACS, flat ΛCDM FLRW equations",
        fontsize=8, style="italic", color="#666666"
    )
    fig2.tight_layout(rect=[0.0, 0.04, 1.0, 0.93])
    fig2.savefig(os.path.join(fig_dir, "flrw_cosmic_time_dipole.png"), dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print(f"\nSaved data to {data_dir} and figures to {fig_dir}")
    return t0_gyr, eta0_gyr


if __name__ == "__main__":
    run_transforms()
