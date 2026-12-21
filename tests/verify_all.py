#!/usr/bin/env python3
"""
Independent Verification Suite for Multi-Scale Relativistic Chronometry
=======================================================================
Independently validates all numerical modules, CSV outputs, calendar
conversions, Meeus benchmark ephemerides, FLRW integrals, IAU 2000 time
scales (Winter Solstice 2026 worked example), and PTA Fisher matrices.

Usage:
    python3 tests/verify_all.py
"""

import os
import sys
import csv
import datetime
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import planetary_projection as pp
import metric_transforms as mt
import pta_noise_budget as pta


def check(cond: bool, msg: str):
    if not cond:
        raise AssertionError(f"FAILED: {msg}")
    print(f"  [PASS] {msg}")


def test_calendar_algorithms():
    print("\n1. Calendar Conversions (vs. Python datetime & Dershowitz-Reingold):")
    # 1a. Verify Gregorian <-> R.D. against Python's built-in datetime.date.toordinal()
    for y in [1, 1582, 1600, 1900, 1977, 2000, 2026, 2096, 2400, 2500, 3000]:
        for m, d in [(1, 1), (2, 28), (3, 20), (12, 21), (12, 31)]:
            rd_ours = pp.gregorian_to_rd(y, m, d)
            rd_std = datetime.date(y, m, d).toordinal()
            assert rd_ours == rd_std, f"Gregorian mismatch for {y}-{m}-{d}: {rd_ours} vs {rd_std}"
            assert pp.rd_to_gregorian(rd_ours) == (y, m, d), f"Round-trip failed for {y}-{m}-{d}"
    check(True, "Gregorian <-> R.D. matches Python datetime.date.toordinal() exactly (years 1-3000)")

    # 1b. Verify Julian <-> R.D. round-trip and exact historical offsets
    known_julian = [
        ((1, 1, 1), (1, 1, 3)),          # Gregorian Jan 1, 1 CE = Julian Jan 3, 1 CE
        ((1582, 3, 20), (1582, 3, 10)),  # 10-day offset in 1582
        ((2000, 3, 20), (2000, 3, 7)),   # 13-day offset in 2000-2099
        ((2026, 3, 20), (2026, 3, 7)),   # 2026 Spring Equinox
        ((2026, 12, 21), (2026, 12, 8)), # 2026 Winter Solstice (Table 2)
        ((2096, 3, 19), (2096, 3, 6)),   # 13-day offset in 2096
        ((2500, 3, 20), (2500, 3, 3)),   # 17-day offset in 2500
        ((3000, 3, 20), (3000, 2, 28)),  # 20-day offset in 3000 (Julian 3000 is leap!)
    ]
    for g_ymd, j_expected in known_julian:
        rd = pp.gregorian_to_rd(*g_ymd)
        j_got = pp.rd_to_julian(rd)
        assert j_got == j_expected, f"Julian mismatch for Greg {g_ymd}: got {j_got}, expected {j_expected}"
        assert pp.julian_to_rd(*j_got) == rd, f"Julian round-trip failed for {j_got}"
    check(True, "Julian <-> R.D. matches exact historical/astronomical Gregorian-Julian offsets (1-3000 CE)")

    # 1c. Verify Persian 2820-yr & Islamic arithmetic benchmark dates (Dershowitz & Reingold)
    rd_2000_eq = pp.gregorian_to_rd(2000, 3, 20)
    check(pp.rd_to_persian_arithmetic(rd_2000_eq) == (1379, 1, 1),
          "Persian 2820-yr arithmetic: 2000-03-20 = 1379-01-01 (Nowruz)")
    rd_2026_ws = pp.gregorian_to_rd(2026, 12, 21)
    check(pp.rd_to_persian_arithmetic(rd_2026_ws) == (1405, 9, 30),
          "Persian 2820-yr arithmetic: 2026-12-21 = 1405-09-30")
    check(pp.rd_to_islamic_arithmetic(rd_2026_ws) == (1448, 7, 11),
          "Islamic arithmetic: 2026-12-21 = 1448-07-11")


def test_meeus_benchmarks():
    print("\n2. Jean Meeus (Ch. 27) Ephemeris Benchmarks:")
    # Meeus Example 27.a: June solstice 1962 -> JDE 2437837.39245
    jde_1962 = pp.meeus_equinox_solstice_jde(1962, "summer")
    err_sec = abs(jde_1962 - 2437837.39245) * 86400.0
    check(err_sec < 1.0, f"Meeus Example 27.a (1962 June solstice): JDE={jde_1962:.5f} (err={err_sec:.2f} s < 1 s)")

    # 2026 seasonal spread
    sp = pp.meeus_equinox_solstice_jde(2026, "spring")
    su = pp.meeus_equinox_solstice_jde(2026, "summer")
    au = pp.meeus_equinox_solstice_jde(2026, "autumn")
    wi = pp.meeus_equinox_solstice_jde(2026, "winter")
    sp_next = pp.meeus_equinox_solstice_jde(2027, "spring")
    lens = [su - sp, au - su, wi - au, sp_next - wi]
    check(abs(sum(lens) - 365.242) < 0.01, f"2026 seasonal sum = {sum(lens):.4f} d (~365.242 d)")
    check(abs((max(lens) - min(lens)) - 4.67) < 0.02, f"2026 Kepler asymmetry spread = {max(lens)-min(lens):.2f} d")


def test_flrw_and_relativistic_scales():
    print("\n3. Layer 0-2 Relativistic Scales & FLRW Cosmology:")
    # Geoid 1 cm & 1 m gravitational redshift
    z_1cm = mt.gravitational_redshift_earth(0.01)
    check(abs(z_1cm - 1.0911e-18) / 1.0911e-18 < 1e-3, f"Geoid 1 cm redshift = {z_1cm:.4e}")

    # FNC tidal shift scaling r^2
    s_1kpc = mt.fnc_cosmological_shift(1e3 * mt.PC_M)
    s_100mpc = mt.fnc_cosmological_shift(100 * mt.MPC_M)
    check(np.isclose(s_100mpc / s_1kpc, (1e5) ** 2, rtol=1e-10),
          "FNC tidal clock shift obeys exact quadratic r^2 scaling")

    # FLRW cosmic & conformal time with radiation Omega_r
    t0, eta0, tz, etaz, _, Tcmb = mt.integrate_flrw_times(np.array([0.0, 1.0, 1090.0]))
    check(abs(t0 - 13.7904) < 0.002, f"Flat LambdaCDM cosmic age t0 = {t0:.4f} Gyr")
    check(abs(eta0 - 46.1327) < 0.01, f"Flat LambdaCDM conformal age eta0 = {eta0:.4f} Gyr")
    check(tz[0] > tz[1] > tz[2] > 0.0, "Cosmic time t(z) is strictly decreasing with redshift z")
    check(350.0 < tz[2] * 1e6 < 390.0, f"Recombination age t(z=1090) = {tz[2]*1e6:.1f} kyr")
    check(abs(Tcmb[2] - 2973.5) < 0.5, f"Recombination temperature T_CMB(1090) = {Tcmb[2]:.1f} K")

    # Worked Example: Winter Solstice 2026 (Table 2 in paper)
    jd_epoch_tt = 2443144.5003725
    jd_ws_tt = pp.meeus_equinox_solstice_jde(2026, "winter")
    dt_sec = (jd_ws_tt - jd_epoch_tt) * 86400.0
    tcg_minus_tt = (mt.L_G / (1.0 - mt.L_G)) * dt_sec
    tcb_minus_tdb = (mt.L_B / (1.0 - mt.L_B)) * dt_sec - mt.TDB_0
    solar_cmb_s = mt.lorentz_rate_shift(mt.V_SUN_CMB)[0] * dt_sec
    dipole_367_s = mt.lorentz_rate_shift(mt.V_SUN_CMB * 3.67)[0] * dt_sec
    check(abs(tcg_minus_tt - 1.099030) < 1e-4, f"Worked Example TCG - TT = +{tcg_minus_tt:.6f} s")
    check(abs(tcb_minus_tdb - 24.451165) < 1e-4, f"Worked Example TCB - TDB = +{tcb_minus_tdb:.6f} s")
    check(abs(solar_cmb_s - 1199.86) < 0.1, f"Worked Example Solar-CMB offset = {solar_cmb_s:.2f} s")
    check(abs(dipole_367_s - 16160.87) < 0.5, f"Worked Example Dipole 3.67x offset = {dipole_367_s:.2f} s")


def test_csv_integrity():
    print("\n4. Generated Data & Figure Integrity:")
    data_dir = os.path.join(REPO_ROOT, "data")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    # Check PTA CSV monotonic scaling
    with open(os.path.join(data_dir, "pta_fisher_summary.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    margs = [float(r["sigma_marg_ns"]) for r in rows]
    check(len(rows) == 5 and all(margs[i] > margs[i + 1] for i in range(4)),
          f"PTA marginalized uncertainty decreases monotonically: {margs[0]} -> {margs[-1]} ns")

    # Check Layer 3 CSV Julian dates match exact offset
    with open(os.path.join(data_dir, "layer3_calendar_projection.csv"), encoding="utf-8") as f:
        l3 = list(csv.DictReader(f))
    row_2026 = [r for r in l3 if r["year"] == "2026"][0]
    check(row_2026["gregorian"] == "2026-03-20" and row_2026["julian"] == "2026-03-07",
          f"CSV 2026 Spring Equinox: Greg={row_2026['gregorian']}, Jul={row_2026['julian']}")
    row_3000 = [r for r in l3 if r["year"] == "3000"][0]
    check(row_3000["julian"] == "3000-02-28" and float(row_3000["delta_t_sec"]) > 3100.0,
          f"CSV 3000 Spring Equinox: Jul={row_3000['julian']}, Delta T={row_3000['delta_t_sec']} s")

    # Check all 6 figures exist and are non-empty
    expected_figs = [
        "pta_network_scaling.png",
        "pulsar_noise_breakdown.png",
        "metric_clock_hierarchy.png",
        "flrw_cosmic_time_dipole.png",
        "tropical_year_calendar_drift.png",
        "earth_rotation_delta_t.png",
    ]
    for fn in expected_figs:
        fp = os.path.join(fig_dir, fn)
        check(os.path.isfile(fp) and os.path.getsize(fp) > 50_000, f"Figure present & valid: {fn}")


if __name__ == "__main__":
    print("===================================================================")
    print(" Running Independent Verification Suite (Layers 0-3)")
    print("===================================================================")
    test_calendar_algorithms()
    test_meeus_benchmarks()
    test_flrw_and_relativistic_scales()
    test_csv_integrity()
    print("\nALL VERIFICATION CHECKS PASSED SUCCESSFULLY.")
