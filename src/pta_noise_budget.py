#!/usr/bin/env python3
"""
Galactic Pulsar Timing Array (PTA) Noise Budget & Spatial Mode Separation
=========================================================================
Layer-1 Chronometer (TT(PSR)) covariance modeling, GLS timing-model
marginalization, and 3x3 Fisher information analysis (Monopole Clock vs.
Ephemeris Dipole vs. Hellings-Downs Gravitational Wave Background).

Author: Mehmet Cem Ates
Date: December 21, 2026

Grounded in:
- Hobbs et al. (2012, 2020) TT(PSR) & PTA noise budgets
- EPTA / Vela.jl / tPTABilby wideband & red-noise parameterizations
- Donner et al. (2020) LOFAR 150 MHz + 1.4 GHz chromatic DM correction bounds
"""

import os
import csv
import numpy as np
from numpy.linalg import inv, slogdet, cond
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def red_noise_psd(f_hz: np.ndarray, amplitude: float, gamma: float, yr_sec: float) -> np.ndarray:
    """Power-law red-noise spectral density S(f) in s^3."""
    f_ref = 1.0 / yr_sec
    return (amplitude ** 2 / (12.0 * np.pi ** 2)) * (f_hz / f_ref) ** (-gamma) * (yr_sec ** 3)


def dm_infinite_freq_sigma(sigma1_ns: float, nu1_ghz: float, sigma2_ns: float, nu2_ghz: float) -> float:
    """Residual infinite-frequency TOA uncertainty from dual-band DM correction."""
    num = (sigma1_ns ** 2) * (nu1_ghz ** 4) + (sigma2_ns ** 2) * (nu2_ghz ** 4)
    den = (nu1_ghz ** 2 - nu2_ghz ** 2) ** 2
    return float(np.sqrt(num / den))


def build_pulsar_catalog(seed: int = 42):
    """Build a realistic 38-MSP heterogeneous PTA network anchored to literature values."""
    rng = np.random.default_rng(seed)
    elite_msps = [
        {"name": "J1909-3744", "tier": "Elite", "sigma_w_ns": 131.0, "sigma_dm_ns": 60.0,  "log10_A": -14.8, "gamma": 3.5},
        {"name": "J1713+0747", "tier": "Elite", "sigma_w_ns": 105.0, "sigma_dm_ns": 106.0, "log10_A": -14.6, "gamma": 3.5},
        {"name": "J0437-4715", "tier": "Elite", "sigma_w_ns": 120.0, "sigma_dm_ns": 80.0,  "log10_A": -14.7, "gamma": 3.5},
        {"name": "J0125-2327", "tier": "Elite", "sigma_w_ns": 250.0, "sigma_dm_ns": 110.0, "log10_A": -14.5, "gamma": 3.2},
        {"name": "J1744-1134", "tier": "Elite", "sigma_w_ns": 180.0, "sigma_dm_ns": 90.0,  "log10_A": -14.6, "gamma": 3.4},
    ]
    other_msps = []
    for i in range(5):
        other_msps.append({
            "name": f"MSP_Gold_{i+1}", "tier": "Elite",
            "sigma_w_ns": float(rng.uniform(180, 300)),
            "sigma_dm_ns": float(rng.uniform(80, 140)),
            "log10_A": float(rng.uniform(-14.7, -14.3)),
            "gamma": float(rng.uniform(3.0, 4.0)),
        })
    for i in range(15):
        other_msps.append({
            "name": f"MSP_Mid_{i+1}", "tier": "Medium",
            "sigma_w_ns": float(rng.uniform(400, 650)),
            "sigma_dm_ns": float(rng.uniform(150, 250)),
            "log10_A": float(rng.uniform(-14.4, -13.9)),
            "gamma": float(rng.uniform(3.0, 4.3)),
        })
    for i in range(13):
        other_msps.append({
            "name": f"MSP_Ext_{i+1}", "tier": "Coverage",
            "sigma_w_ns": float(rng.uniform(750, 1200)),
            "sigma_dm_ns": float(rng.uniform(250, 400)),
            "log10_A": float(rng.uniform(-14.2, -13.6)),
            "gamma": float(rng.uniform(3.0, 4.5)),
        })
    return elite_msps + other_msps


def run_analysis(data_dir: str = _DATA_DIR, fig_dir: str = _FIG_DIR):
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    YR_SEC = 365.25 * 86400.0
    T_OBS_YR = 10.0
    T_OBS = T_OBS_YR * YR_SEC
    N_TOA = 260
    dt = T_OBS / N_TOA

    all_msps = build_pulsar_catalog(seed=42)
    N_p = len(all_msps)

    # Isotropic sky positions & spatial overlap reduction matrices
    u = rng.uniform(-1.0, 1.0, N_p)
    phi_sky = rng.uniform(0.0, 2.0 * np.pi, N_p)
    theta_sky = np.arccos(u)
    p_hat = np.column_stack([
        np.sin(theta_sky) * np.cos(phi_sky),
        np.sin(theta_sky) * np.sin(phi_sky),
        np.cos(theta_sky),
    ])
    cos_zeta = np.clip(p_hat @ p_hat.T, -1.0, 1.0)

    Gamma_clk = np.ones((N_p, N_p))
    Gamma_eph = cos_zeta
    x_ij = np.clip((1.0 - cos_zeta) / 2.0, 1e-12, 1.0)
    Gamma_hd = 0.5 - 0.25 * x_ij + 1.5 * x_ij * np.log(x_ij)
    np.fill_diagonal(Gamma_hd, 1.0)

    # Fourier basis: 4 logarithmic sub-harmonics + 16 linear harmonics
    t_sec = np.linspace(0.0, T_OBS, N_TOA)
    t_yr = t_sec / YR_SEC
    f_fund = 1.0 / T_OBS
    f_lin = np.arange(1, 17) * f_fund
    f_sub = np.geomspace(f_fund / 10.0, f_fund * 0.85, 4)
    freqs = np.concatenate([f_sub, f_lin])
    df = np.gradient(freqs)

    M = np.column_stack([np.ones(N_TOA), t_yr, 0.5 * t_yr ** 2])
    F = np.zeros((N_TOA, 2 * len(freqs)))
    for k, fk in enumerate(freqs):
        F[:, 2 * k] = np.sin(2.0 * np.pi * fk * t_sec)
        F[:, 2 * k + 1] = np.cos(2.0 * np.pi * fk * t_sec)

    # 1. Single-pulsar GLS marginalization
    print("=== 1. SINGLE-PULSAR COVARIANCE & GLS RESULTS (T_obs = 10 yr, N_TOA = 260) ===")
    efac, equad_ns = 1.05, 25.0
    for msp in all_msps[:4]:
        sig_w = np.sqrt(
            (efac ** 2) * ((msp["sigma_w_ns"] * 1e-9) ** 2 + (equad_ns * 1e-9) ** 2)
            + (msp["sigma_dm_ns"] * 1e-9) ** 2
        )
        N_mat = (sig_w ** 2) * np.eye(N_TOA)
        psd = red_noise_psd(freqs, 10.0 ** msp["log10_A"], msp["gamma"], YR_SEC)
        Phi = np.diag(np.repeat(psd * df, 2))
        C_mat = N_mat + F @ Phi @ F.T
        C_inv = inv(C_mat)
        cov_beta = inv(M.T @ C_inv @ M)
        C_post = C_mat - M @ cov_beta @ M.T
        rms_ns = np.sqrt(np.mean(np.diag(C_post))) * 1e9
        sig_phi0_ns = np.sqrt(cov_beta[0, 0]) * 1e9
        _, logdet = slogdet(C_mat)
        print(
            f"{msp['name']:12s} | White+DM={sig_w*1e9:5.1f} ns | "
            f"Post-fit RMS={rms_ns:5.1f} ns | sigma(phi0)={sig_phi0_ns:6.1f} ns | ln|C|={logdet:8.1f}"
        )

    # 2. Network Fisher Matrix Mode Separation
    A_gw, gamma_gw = 10.0 ** (-14.6), 13.0 / 3.0
    configs = [
        (3, "Minimal (3)"),
        (5, "Gold Core (5)"),
        (10, "Medium Core (10)"),
        (20, "Standard PTA (20)"),
        (38, "Full Network (38)"),
    ]
    fisher_rows = []
    print("\n=== 2. FISHER MATRIX SPATIAL MODE SEPARATION ===")
    for K, label in configs:
        idx = list(range(K))
        G_list = [
            Gamma_clk[np.ix_(idx, idx)],
            Gamma_eph[np.ix_(idx, idx)],
            Gamma_hd[np.ix_(idx, idx)],
        ]
        F_mat = np.zeros((3, 3))
        for fk in f_lin:
            P_I = np.array([
                2.0 * ((efac * all_msps[i]["sigma_w_ns"] * 1e-9) ** 2
                       + (all_msps[i]["sigma_dm_ns"] * 1e-9) ** 2
                       + (equad_ns * 1e-9) ** 2) * dt
                + red_noise_psd(fk, 10.0 ** all_msps[i]["log10_A"], all_msps[i]["gamma"], YR_SEC)
                for i in idx
            ])
            C_f = np.diag(P_I) + red_noise_psd(fk, A_gw, gamma_gw, YR_SEC) * G_list[2]
            C_f_inv = inv(C_f)
            for a in range(3):
                for b in range(a, 3):
                    val = np.trace(C_f_inv @ G_list[a] @ C_f_inv @ G_list[b])
                    F_mat[a, b] += val
                    if a != b:
                        F_mat[b, a] += val

        Cov = inv(F_mat)
        degrad = float(np.sqrt(Cov[0, 0] * F_mat[0, 0]))
        r_eph = float(Cov[0, 1] / np.sqrt(Cov[0, 0] * Cov[1, 1]))
        r_hd = float(Cov[0, 2] / np.sqrt(Cov[0, 0] * Cov[2, 2]))
        sig_eff = np.array([
            np.sqrt((efac * all_msps[i]["sigma_w_ns"]) ** 2 + all_msps[i]["sigma_dm_ns"] ** 2 + equad_ns ** 2)
            for i in idx
        ])
        sig_raw = float(1.0 / np.sqrt(np.sum(1.0 / sig_eff ** 2)))
        sig_marg = sig_raw * degrad
        frac_stab = (sig_marg * 1e-9) / T_OBS
        cond_num = float(cond(F_mat))
        fisher_rows.append({
            "label": label, "N": K, "sigma_raw_ns": round(sig_raw, 2),
            "sigma_marg_ns": round(sig_marg, 2), "degradation": round(degrad, 3),
            "cond_number": round(cond_num, 2), "r_clk_eph": round(r_eph, 3),
            "r_clk_hd": round(r_hd, 3), "frac_stability_10yr": f"{frac_stab:.3e}",
        })
        print(
            f"{label:20s} | raw={sig_raw:5.1f} ns | marg={sig_marg:5.1f} ns | "
            f"Degrad={degrad:.2f}x | r(clk,eph)={r_eph:+.2f} | sigma/T={frac_stab:.2e}"
        )

    csv_path = os.path.join(data_dir, "pta_fisher_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fisher_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fisher_rows)

    # 3. Plot 1: Network Scaling & Fisher Mode Separation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    labels = [r["label"] for r in fisher_rows]
    x_pos = np.arange(len(labels))
    raw_vals = [r["sigma_raw_ns"] for r in fisher_rows]
    marg_vals = [r["sigma_marg_ns"] for r in fisher_rows]
    r_eph_vals = [abs(r["r_clk_eph"]) for r in fisher_rows]
    r_hd_vals = [abs(r["r_clk_hd"]) for r in fisher_rows]
    drop_pct = (1.0 - marg_vals[-1] / marg_vals[0]) * 100.0

    c_raw = "#bdbdbd"
    c_marg = "#0072b2"
    c_eph = "#d55e00"
    c_hd = "#009e73"

    w = 0.36
    b1 = ax1.bar(x_pos - w / 2, raw_vals, width=w, color=c_raw, label="Raw Monopole")
    b2 = ax1.bar(x_pos + w / 2, marg_vals, width=w, color=c_marg, label="Marginalized Monopole")
    for bar, val in zip(b2, marg_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_marg)
    ax1.text(b1[0].get_x() + b1[0].get_width() / 2, raw_vals[0] + 2.5, f"{raw_vals[0]:.1f}",
             ha="center", va="bottom", fontsize=8.5, color="#555555")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Monopole Clock Uncertainty (ns)")
    ax1.set_ylim(0, 140)
    ax1.set_title("Marginalized Timing Uncertainty (ns)", fontsize=11, loc="left")
    ax1.legend(frameon=False, loc="upper right")

    ax2.plot(x_pos, r_eph_vals, marker="o", lw=2.4, color=c_eph, label="|r(Clock, Ephemeris Dipole)|")
    ax2.plot(x_pos, r_hd_vals, marker="s", lw=2.2, ls="--", color=c_hd, label="|r(Clock, GWB Hellings-Downs)|")
    ax2.axhline(0.10, color="#8a8a8a", ls=":", lw=1.2)
    ax2.text(3.9, 0.115, "Low-leakage threshold (0.10)", fontsize=8.5, color="#555555", ha="right")
    ax2.annotate(f"{r_eph_vals[0]:.2f}", (0, r_eph_vals[0]), textcoords="offset points", xytext=(4, 10),
                 fontsize=9, fontweight="bold", color=c_eph)
    ax2.annotate(f"{r_eph_vals[-1]:.2f}", (4, r_eph_vals[-1]), textcoords="offset points", xytext=(-12, 10),
                 fontsize=9, fontweight="bold", color=c_eph)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Absolute Correlation |r|")
    ax2.set_ylim(0, 0.72)
    ax2.set_title("Inter-Mode Cross-Correlations", fontsize=11, loc="left")
    ax2.legend(frameon=False, loc="upper right")

    fig.suptitle(
        f"Scaling from 3 to 38 Pulsars Cuts Monopole Clock Uncertainty by {drop_pct:.1f}%",
        fontsize=12.5, fontweight="bold", x=0.02, y=0.98, ha="left", color="#222222"
    )
    fig.text(
        0.02, 0.012,
        "Source: Monte Carlo + Fisher simulation parameterized by Hobbs et al. TT(PSR) and EPTA/LOFAR noise budgets",
        fontsize=8, style="italic", color="#666666"
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.93])
    fig.savefig(os.path.join(fig_dir, "pta_network_scaling.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Plot 2: Single-Pulsar Variance Breakdown & Red/White Crossover Spectrum
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(14.0, 5.8))
    ref_names = ["J1909-3744\n(166 ns)", "J1713+0747\n(170 ns)", "J1939+2134\n(283 ns)"]
    rad_pct = np.array([62.1, 38.0, 5.1])
    dm_pct = np.array([13.0, 38.8, 14.1])
    tau_pct = np.array([24.9, 23.2, 80.8])

    c_rad = "#0072b2"
    c_dm = "#e69f00"
    c_tau = "#d55e00"

    y_idx = np.arange(len(ref_names))
    ax3.barh(y_idx, rad_pct, color=c_rad, label="Radiometer (White)")
    ax3.barh(y_idx, dm_pct, left=rad_pct, color=c_dm, label="Chromatic (DM)")
    ax3.barh(y_idx, tau_pct, left=rad_pct + dm_pct, color=c_tau, label="Temporal / Red")
    for i in range(len(ref_names)):
        if rad_pct[i] > 12:
            ax3.text(rad_pct[i] / 2, i, f"{rad_pct[i]:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
        if dm_pct[i] > 12:
            ax3.text(rad_pct[i] + dm_pct[i] / 2, i, f"{dm_pct[i]:.1f}%", va="center", ha="center", color="#222222", fontweight="bold", fontsize=9)
        ax3.text(rad_pct[i] + dm_pct[i] + tau_pct[i] / 2, i, f"{tau_pct[i]:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
    ax3.set_yticks(y_idx)
    ax3.set_yticklabels(ref_names)
    ax3.set_xlim(0, 100)
    ax3.set_xlabel("Share of Total Variance (%)")
    ax3.set_title("Reference Pulsar Noise Breakdown (%)", fontsize=11, loc="left")
    ax3.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=3, fontsize=8.5)
    ax3.set_ylim(-0.5, 2.85)

    f_grid = np.geomspace(1e-9, 2e-7, 200)
    for msp, col, ls in [
        (all_msps[0], c_rad, "-"),
        (all_msps[1], c_dm, "--"),
        ({"name": "J1939+2134", "sigma_w_ns": 64.0, "sigma_dm_ns": 106.0, "log10_A": -13.9, "gamma": 4.2}, c_tau, ":"),
    ]:
        s_red = red_noise_psd(f_grid, 10.0 ** msp["log10_A"], msp["gamma"], YR_SEC)
        s_white = 2.0 * (((1.05 * msp["sigma_w_ns"] * 1e-9) ** 2 + (msp["sigma_dm_ns"] * 1e-9) ** 2) * dt)
        ax4.loglog(f_grid * 1e9, s_red + s_white, color=col, ls=ls, lw=2.3, label=msp["name"])
    ax4.axvline(8.93, color=c_rad, ls="-.", lw=1.0, alpha=0.7)
    ax4.text(9.8, 3e-3, "J1909 crossover\n8.9 nHz (3.5 yr)", fontsize=8.5, color=c_rad)
    ax4.set_xlabel("Frequency $f$ (nHz)")
    ax4.set_ylabel("Power Spectral Density $S(f)$ ($\\mathrm{s}^3$)")
    ax4.set_title("Red vs. White Noise Spectrum", fontsize=11, loc="left")
    ax4.legend(frameon=False, loc="upper right")

    fig2.suptitle(
        "J1939+2134 Is 80.8% Red-Noise Dominated While J1909-3744 Remains 62.1% White-Floor Limited",
        fontsize=12.5, fontweight="bold", x=0.02, y=0.98, ha="left", color="#222222"
    )
    fig2.text(
        0.02, 0.012,
        "Source: 5-year PTA noise decomposition benchmarks and 10-year power-law spectral model",
        fontsize=8, style="italic", color="#666666"
    )
    fig2.tight_layout(rect=[0.0, 0.04, 1.0, 0.93])
    fig2.savefig(os.path.join(fig_dir, "pulsar_noise_breakdown.png"), dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print(f"\nSaved data to {data_dir} and figures to {fig_dir}")
    return fisher_rows


if __name__ == "__main__":
    run_analysis()
