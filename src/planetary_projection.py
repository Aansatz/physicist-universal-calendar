#!/usr/bin/env python3
"""
Layer 3 Numerical Module: Planetary & Cultural Calendar Projection
==================================================================
- Timescale Chain: TCB <-> TDB <-> TT <-> UT (Delta T) <-> R.D. (Rata Die)
- Jean Meeus (Ch. 27, Tables 27.B & 27.C) Equinox/Solstice Engine
- Dershowitz & Reingold: R.D. Projection to Gregorian, Julian, Persian, Islamic
- Long-Term Tropical Year Shortening & Cumulative Calendar Drift Analysis

Author: Mehmet Cem Ates
Date: December 21, 2026

Usage:
    pip install numpy matplotlib
    python3 src/planetary_projection.py
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_REPO_ROOT, "data")
_FIG_DIR = os.path.join(_REPO_ROOT, "figures")
os.makedirs(_DATA_DIR, exist_ok=True)
os.makedirs(_FIG_DIR, exist_ok=True)

C_BLUE = "#0072b2"
C_ORANGE = "#e69f00"
C_GREEN = "#009e73"
C_VERM = "#d55e00"
C_PURPLE = "#cc79a7"
C_SKY = "#56b4e9"
C_INK = "#222222"
C_MUTE = "#888888"
C_GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": C_GRID,
    "grid.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

JD_J2000 = 2451545.0
RD_EPOCH_OFFSET = 1721424.5  # R.D. 1 = Gregorian 0001-01-01 = JD 1721425.5 (0h UT)

TABLE_27C = [
    (485, 324.96,   1934.136), (203, 337.23,  32964.467), (199, 342.08,     20.186),
    (182,  27.85, 445267.112), (156,  73.14,  45036.886), (136, 171.52,  22518.443),
    ( 77, 222.54,  65928.934), ( 74, 296.72,   3034.906), ( 70, 243.58,   9037.513),
    ( 58, 119.81,  33718.147), ( 52, 297.17,    150.678), ( 50,  21.02,   2281.226),
    ( 45, 247.54,  29929.562), ( 44, 325.15,  31555.956), ( 29,  60.93,   4443.417),
    ( 18, 155.12,  67555.328), ( 17, 288.79,   4562.452), ( 16, 198.04,  62894.029),
    ( 14, 199.76,  31436.921), ( 12,  95.39,  14577.848), ( 12, 287.11,  31931.756),
    ( 12, 320.81,  34777.259), (  9, 227.73,   1222.114), (  8,  15.45,  16859.074),
]

TABLE_27B = {
    "spring": (2451623.80984, 365242.37404,  0.05169, -0.00411, -0.00057),
    "summer": (2451716.56767, 365241.62603,  0.00325,  0.00888, -0.00030),
    "autumn": (2451810.21715, 365242.01767, -0.11575,  0.00337,  0.00078),
    "winter": (2451900.05952, 365242.74049, -0.06223, -0.00823,  0.00032),
}


def meeus_equinox_solstice_jde(year: int, season: str) -> float:
    c0, c1, c2, c3, c4 = TABLE_27B[season]
    Y = (year - 2000.0) / 1000.0
    jde0 = c0 + c1 * Y + c2 * Y**2 + c3 * Y**3 + c4 * Y**4
    T = (jde0 - JD_J2000) / 36525.0
    W = 35999.373 * T - 2.47
    d_lam = 1.0 + 0.0334 * np.cos(np.deg2rad(W)) + 0.0007 * np.cos(np.deg2rad(2.0 * W))
    S = sum(A * np.cos(np.deg2rad(B + C * T)) for A, B, C in TABLE_27C)
    return jde0 + (0.00001 * S) / d_lam


def meeus_mean_seasonal_year_len(year: int, season: str) -> float:
    """Analytical derivative of Table 27.B polynomial: d(JDE_0)/d(year) (secular seasonal year)."""
    _, c1, c2, c3, c4 = TABLE_27B[season]
    Y = (year - 2000.0) / 1000.0
    return (c1 + 2.0 * c2 * Y + 3.0 * c3 * (Y**2) + 4.0 * c4 * (Y**3)) / 1000.0


def delta_t_model_sec(year: float) -> float:
    """
    Epoch-consistent Delta T = TT - UT (seconds):
    - Historical (year < 1950): Morrison & Stephenson (2004) 1820-anchored parabola
      (-20 + 32 * ((y - 1820)/100)^2), matching ~161 s in 1582 CE.
    - Modern IERS benchmarks: 63.8 s (2000), 69.2 s (2026).
    - Future secular benchmark (year > 2026): J2000-anchored quadratic
      63.8 + 31.0 * ((y - 2000)/100)^2 (~3164 s / 52.7 min at 3000 CE).
    """
    if year == 2000:
        return 63.8
    if year == 2026:
        return 69.2
    if year < 1950:
        u = (year - 1820.0) / 100.0
        return -20.0 + 32.0 * (u ** 2)
    cy = (year - 2000.0) / 100.0
    return 63.8 + 31.0 * (cy ** 2)


def jde_to_proleptic_gregorian_utc_str(jde: float, delta_t_sec: float) -> str:
    """Convert JDE (TT) to proleptic Gregorian UTC timestamp string."""
    jd_ut = jde - delta_t_sec / 86400.0
    rd = jd_to_rd(jd_ut)
    year, month, day = rd_to_gregorian(rd)
    frac_day = (jd_ut - RD_EPOCH_OFFSET) - rd
    total_minutes = int(round(frac_day * 1440.0))
    if total_minutes >= 1440:
        rd += 1
        total_minutes -= 1440
        year, month, day = rd_to_gregorian(rd)
    hour, minute = divmod(total_minutes, 60)
    return f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d} UT"


def jd_to_rd(jd: float) -> int:
    return int(np.floor(jd - RD_EPOCH_OFFSET))


def gregorian_to_rd(year: int, month: int, day: int) -> int:
    y = year - 1
    rd = 365 * y + (y // 4) - (y // 100) + (y // 400) + (367 * month - 362) // 12
    is_leap = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
    if month > 2:
        rd += -1 if is_leap else -2
    return rd + day


def rd_to_gregorian(rd: int) -> tuple:
    d0 = rd - 1
    n400, d1 = divmod(d0, 146097)
    n100, d2 = divmod(d1, 36524)
    n4, d3 = divmod(d2, 1461)
    n1 = d3 // 365
    year = 400 * n400 + 100 * n100 + 4 * n4 + n1
    if n100 != 4 and n1 != 4:
        year += 1
    prior_days = rd - gregorian_to_rd(year, 1, 1)
    is_leap = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
    corr = 0 if rd < gregorian_to_rd(year, 3, 1) else (1 if is_leap else 2)
    month = (12 * (prior_days + corr) + 373) // 367
    day = rd - gregorian_to_rd(year, month, 1) + 1
    return year, month, day


def julian_to_rd(year: int, month: int, day: int) -> int:
    """
    Dershowitz & Reingold Eq. (3.3): julian_epoch = -1 (Dec 30, 0 CE Gregorian).
    fixed_from_julian = (julian_epoch - 1) + 365*(y - 1) + ... + day = -2 + ...
    """
    y_adj = year if year < 0 else year - 1
    is_leap = (year % 4 == 0) if year > 0 else (year % 4 == 3)
    val = -2 + 365 * y_adj + (y_adj // 4) + (367 * month - 362) // 12
    if month > 2:
        val += -1 if is_leap else -2
    return val + day


def rd_to_julian(rd: int) -> tuple:
    """Dershowitz & Reingold Eq. (3.4): exact inverse of julian_to_rd."""
    approx = (4 * (rd + 1) + 1464) // 1461
    year = approx if approx > 0 else approx - 1
    is_leap = (year % 4 == 0) if year > 0 else (year % 4 == 3)
    prior = rd - julian_to_rd(year, 1, 1)
    corr = 0 if rd < julian_to_rd(year, 3, 1) else (1 if is_leap else 2)
    month = (12 * (prior + corr) + 373) // 367
    day = rd - julian_to_rd(year, month, 1) + 1
    return year, month, day


def rd_to_islamic_arithmetic(rd: int) -> tuple:
    ISLAMIC_EPOCH = 227015
    year = (30 * (rd - ISLAMIC_EPOCH) + 10646) // 10631

    def isl_to_rd(y, m, d):
        return d + int(np.ceil(29.5 * (m - 1))) + (y - 1) * 354 + (3 + 11 * y) // 30 + ISLAMIC_EPOCH - 1

    prior = rd - isl_to_rd(year, 1, 1)
    month = (11 * prior + 330) // 325
    day = rd - isl_to_rd(year, month, 1) + 1
    return year, month, day


def rd_to_persian_arithmetic(rd: int) -> tuple:
    PERSIAN_EPOCH = 226896

    def persian_to_rd(p_year, month, day):
        y = p_year - 474 if p_year > 0 else p_year - 473
        year = (y % 2820) + 474
        return (PERSIAN_EPOCH - 1 + 1029983 * (y // 2820)
                + 365 * (year - 1) + (682 * year - 110) // 2816
                + (31 * (month - 1) if month <= 7 else 30 * (month - 1) + 6) + day)

    d0 = rd - persian_to_rd(475, 1, 1)
    n2820, d1 = divmod(d0, 1029983)
    y2820 = 2820 if d1 == 1029982 else (128 * d1 + 46878) // 46751
    year = 474 + 2820 * n2820 + y2820
    if year <= 0:
        year -= 1
    doy = rd - persian_to_rd(year, 1, 1) + 1
    month = int(np.ceil(doy / 31.0)) if doy <= 186 else int(np.ceil((doy - 6) / 30.0))
    day = rd - persian_to_rd(year, month, 1) + 1
    return year, month, day


def run_projection(data_dir: str = _DATA_DIR, fig_dir: str = _FIG_DIR):
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Secular seasonal year lengths (1000 - 3000 CE) & calendar drift
    years_range = np.arange(1000, 3001, 25)
    len_spring = [meeus_mean_seasonal_year_len(int(y), "spring") for y in years_range]
    len_summer = [meeus_mean_seasonal_year_len(int(y), "summer") for y in years_range]
    len_autumn = [meeus_mean_seasonal_year_len(int(y), "autumn") for y in years_range]
    len_winter = [meeus_mean_seasonal_year_len(int(y), "winter") for y in years_range]
    len_tropical = [365.24218967 - 6.16187e-6 * ((y - 2000.0) / 100.0) for y in years_range]

    drift_years = np.arange(2000, 5001, 50)
    dt_yr = drift_years - 2000.0
    true_trop_days = 365.24218967 * dt_yr - 0.5 * 6.16187e-8 * (dt_yr ** 2)
    drift_julian = 365.25 * dt_yr - true_trop_days
    drift_greg = 365.2425 * dt_yr - true_trop_days
    drift_french = 365.24225 * dt_yr - true_trop_days
    drift_persian = (365.0 + 683.0 / 2820.0) * dt_yr - true_trop_days

    seasons_en = [
        ("spring", "Spring Equinox "),
        ("summer", "Summer Solstice"),
        ("autumn", "Autumn Equinox "),
        ("winter", "Winter Solstice"),
    ]
    print("=== LAYER 3: 2026 SEASONS AND CALENDAR PROJECTIONS ===")
    jde_2026 = {}
    dt_2026 = delta_t_model_sec(2026)
    for s_key, s_name in seasons_en:
        jde = meeus_equinox_solstice_jde(2026, s_key)
        jde_2026[s_key] = jde
        jd_ut = jde - dt_2026 / 86400.0
        rd = jd_to_rd(jd_ut)
        greg = "{:04d}-{:02d}-{:02d}".format(*rd_to_gregorian(rd))
        jul = "{:04d}-{:02d}-{:02d}".format(*rd_to_julian(rd))
        pers = "{:04d}-{:02d}-{:02d}".format(*rd_to_persian_arithmetic(rd))
        isla = "{:04d}-{:02d}-{:02d}".format(*rd_to_islamic_arithmetic(rd))
        print(
            f"{s_name} | JDE={jde:.5f} | {jde_to_proleptic_gregorian_utc_str(jde, dt_2026)} | "
            f"R.D.={rd} | Greg={greg} | Jul={jul} | Persian={pers} | Islamic={isla}"
        )

    sp_len = jde_2026["summer"] - jde_2026["spring"]
    su_len = jde_2026["autumn"] - jde_2026["summer"]
    au_len = jde_2026["winter"] - jde_2026["autumn"]
    wi_len = meeus_equinox_solstice_jde(2027, "spring") - jde_2026["winter"]
    print(f"\n2026 Seasonal Lengths (Kepler 2nd Law): Spring={sp_len:.2f}d, Summer={su_len:.2f}d, Autumn={au_len:.2f}d, Winter={wi_len:.2f}d")

    print("\n=== CUMULATIVE CALENDAR DRIFT TO 5000 CE (3000 YR) ===")
    print(f"Julian (365.25000 d)            : +{drift_julian[-1]:.2f} days")
    print(f"Gregorian (365.24250 d)         : +{drift_greg[-1]:.2f} days (+{drift_greg[-1]*24:.1f} hr)")
    print(f"French Arithmetic (365.24225 d) : +{drift_french[-1]:.2f} days (+{drift_french[-1]*24:.1f} hr)")
    print(f"Persian 2820-yr (365.24220 d)   : +{drift_persian[-1]:.2f} days (+{drift_persian[-1]*24:.1f} hr)")

    # Forward Earth rotation deceleration (2000 to 3000 CE)
    cy_grid = np.linspace(0.0, 10.0, 300)
    yrs_dt = 2000.0 + cy_grid * 100.0
    delta_t_obs = 63.8 + 31.0 * (cy_grid ** 2)
    delta_t_tidal = 63.8 + (2.3e-3 * 36525.0 / 2.0) * (cy_grid ** 2)
    delta_t_low = 63.8 + (1.7e-3 * 36525.0 / 2.0) * (cy_grid ** 2)
    delta_t_ms2004 = -20.0 + 32.0 * ((yrs_dt - 1820.0) / 100.0) ** 2

    print("\n=== EARTH ROTATION DECELERATION (2000 -> 3000 CE) ===")
    print(f"Pure Tidal Band (1.7-2.3 ms/cy)  : Delta T ~ {delta_t_low[-1]:.0f} - {delta_t_tidal[-1]:.0f} s")
    print(f"J2000 Quadratic (31 s/cy^2)      : Delta T ~ {delta_t_obs[-1]:.0f} s ({delta_t_obs[-1]/60:.1f} min)")
    print(f"Morrison-Stephenson (1820 ref.)  : Delta T ~ {delta_t_ms2004[-1]:.0f} s ({delta_t_ms2004[-1]/60:.1f} min)")

    # Save CSV with epoch-consistent Delta T and exact Julian dates
    csv_path = os.path.join(data_dir, "layer3_calendar_projection.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "year", "spring_equinox_jde", "delta_t_sec", "spring_utc_gregorian",
            "rd", "gregorian", "julian", "persian_arith", "islamic_arith", "tropical_year_days"
        ])
        for yr in [1582, 2000, 2026, 2096, 2500, 3000]:
            jde = meeus_equinox_solstice_jde(yr, "spring")
            dt_s = delta_t_model_sec(yr)
            jd_ut = jde - dt_s / 86400.0
            rd = jd_to_rd(jd_ut)
            T_c = (yr - 2000.0) / 100.0
            trop = 365.24218967 - 6.16187e-6 * T_c
            w.writerow([
                yr, f"{jde:.6f}", f"{dt_s:.1f}", jde_to_proleptic_gregorian_utc_str(jde, dt_s), rd,
                "{:04d}-{:02d}-{:02d}".format(*rd_to_gregorian(rd)),
                "{:04d}-{:02d}-{:02d}".format(*rd_to_julian(rd)),
                "{:04d}-{:02d}-{:02d}".format(*rd_to_persian_arithmetic(rd)),
                "{:04d}-{:02d}-{:02d}".format(*rd_to_islamic_arithmetic(rd)),
                f"{trop:.7f}",
            ])

    # Figure 1: Seasonal Year Lengths & Calendar Drift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8))

    ax1.plot(years_range, len_winter, color=C_BLUE, lw=2.2, label="Winter Solstice Year")
    ax1.plot(years_range, len_autumn, color=C_ORANGE, lw=2.2, label="Autumn Equinox Year")
    ax1.plot(years_range, len_spring, color=C_GREEN, lw=2.2, label="Spring Equinox Year")
    ax1.plot(years_range, len_summer, color=C_PURPLE, lw=2.2, label="Summer Solstice Year")
    ax1.plot(years_range, len_tropical, color=C_INK, lw=2.2, ls="--", label="Mean Tropical Year")
    ax1.axhline(365.2425, color=C_VERM, ls=":", lw=1.8, label="Gregorian (365.24250 d)")
    ax1.axhline(365 + 683 / 2820, color=C_SKY, ls="-.", lw=1.8, label="Persian Arith. (365.24220 d)")
    y_fmt = ScalarFormatter(useOffset=False)
    y_fmt.set_scientific(False)
    ax1.yaxis.set_major_formatter(y_fmt)
    ax1.set_ylim(365.2414, 365.2432)
    ax1.set_xlabel("Gregorian Year")
    ax1.set_ylabel("Year Length (Days / 86,400 s)")
    ax1.set_title("Secular Seasonal Years & Mean Tropical Year (1000–3000 CE)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92)

    ax2.plot(drift_years, drift_julian, color=C_VERM, lw=2.2, label=f"Julian (+{drift_julian[-1]:.2f} d)")
    ax2.plot(drift_years, drift_greg, color=C_BLUE, lw=2.2, label=f"Gregorian (+{drift_greg[-1]:.2f} d)")
    ax2.plot(drift_years, drift_french, color=C_ORANGE, lw=2.0, ls="--", label=f"French Arith. (+{drift_french[-1]:.2f} d)")
    ax2.plot(drift_years, drift_persian, color=C_GREEN, lw=2.2, label=f"Persian 2820-yr (+{drift_persian[-1]:.2f} d)")
    ax2.axhline(1.0, color=C_MUTE, ls=":", lw=1.2)
    ax2.text(4950, 1.55, "1-Day Drift Threshold", fontsize=8.5, color="#555555", ha="right")
    ax2.set_xlabel("Gregorian Year (Referenced to 2000 CE)")
    ax2.set_ylabel("Cumulative Drift vs. Tropical Year (Days)")
    ax2.set_title("3000-Year Cumulative Drift of Arithmetic Calendars", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Persian 2820-Yr Cycle Drifts +0.30 Days Over 3000 Years vs. +1.21 Days for Gregorian",
        fontsize=12.5, fontweight="bold", x=0.02, y=0.97, ha="left", color=C_INK
    )
    fig.text(
        0.02, 0.015,
        "Source: Jean Meeus (Ch. 27, Table 27.B) & Dershowitz-Reingold (R.D. & Fig. 14.7)",
        fontsize=8, style="italic", color=C_MUTE
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.93])
    plt.savefig(os.path.join(fig_dir, "tropical_year_calendar_drift.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Earth Rotation Deceleration (Delta T, 2000-3000 CE) & Season Asymmetry
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8))

    ax1.fill_between(yrs_dt, delta_t_low, delta_t_tidal, color=C_SKY, alpha=0.32,
                     label="Pure Tidal Friction Band (1.7–2.3 ms/cy)")
    ax1.plot(yrs_dt, delta_t_obs, color=C_VERM, lw=2.4,
             label="J2000 Quadratic ΔT = 63.8 + 31 T² (≈52.7 min)")
    ax1.plot(yrs_dt, delta_t_ms2004, color=C_INK, lw=1.6, ls="--",
             label="Morrison–Stephenson 1820 Ref. (≈73.9 min)")
    ax1.annotate(
        f"3000 CE: ~{delta_t_obs[-1]/60:.1f} min\n({delta_t_obs[-1]:.0f} s)",
        xy=(3000, delta_t_obs[-1]),
        xytext=(2580, 950),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.2),
        fontsize=9, fontweight="bold", color=C_VERM,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#f0d0c0", alpha=0.92),
    )
    ax1.set_xlim(2000, 3030)
    ax1.set_ylim(0, 4800)
    ax1.set_xlabel("Year (CE)")
    ax1.set_ylabel("Cumulative Time Offset ΔT = TT − UT (seconds)")
    ax1.set_title("Earth Rotation Deceleration (2000–3000 CE)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.92)

    s_labels = ["Spring\n(0°→90°)", "Summer\n(90°→180°)", "Autumn\n(180°→270°)", "Winter\n(270°→360°)"]
    s_vals = [sp_len, su_len, au_len, wi_len]
    mean_s = float(np.mean(s_vals))
    bars = ax2.bar(s_labels, s_vals, color=[C_GREEN, C_ORANGE, C_VERM, C_BLUE], width=0.55)
    ax2.axhline(mean_s, color=C_INK, ls="--", lw=1.3, label=f"Mean ({mean_s:.2f} d)")
    ax2.set_ylim(85, 96)
    for b, v in zip(bars, s_vals):
        y_txt = v + 0.25 if v >= mean_s else v - 0.55
        txt_col = C_INK if v >= mean_s else "white"
        ax2.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.2f} d",
                 ha="center", va="bottom" if v >= mean_s else "top",
                 fontweight="bold", fontsize=9.5, color=txt_col)
    ax2.set_ylabel("Season Duration (Days)")
    ax2.set_title("2026 Seasonal Duration Asymmetry (Kepler's 2nd Law)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Earth Rotation Drifts ~53–74 Min by 3000 CE While Elliptic Orbit Creates a 4.67-Day Seasonal Spread",
        fontsize=12.2, fontweight="bold", x=0.02, y=0.97, ha="left", color=C_INK
    )
    fig.text(
        0.02, 0.015,
        "Source: Tidal deceleration benchmarks (1.7–2.3 ms/cy), Morrison & Stephenson (2004), Meeus Ch. 27 & Newton (1700)",
        fontsize=8, style="italic", color=C_MUTE
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.93])
    plt.savefig(os.path.join(fig_dir, "earth_rotation_delta_t.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved data to {data_dir} and figures to {fig_dir}")


if __name__ == "__main__":
    run_projection()
