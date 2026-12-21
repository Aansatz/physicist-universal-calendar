# Multi-Scale Relativistic Chronometry & Universal Calendar Architecture

**Author:** Mehmet Cem Ateş  
**Date:** December 21, 2026  

A four-layer, torsion-free general-relativistic timekeeping and calendar architecture that separates physical chronometry (Layers 0–2) from planetary and cultural calendar projections (Layer 3).

---

## Architecture Overview

| Layer | Scope & Frame | Metric / Model | Primary Output |
| :--- | :--- | :--- | :--- |
| **Layer 0** | Local observer proper time $\tau_{\mathrm{obs}}$ | Orthonormal Cartan tetrads, FNC, Conformal Fermi Coordinates (CFC) | Local tidal & peculiar-velocity clock rates ($\Delta f/f$) |
| **Layer 1** | Solar System & Galactic chronometer | IAU 2000 `GCRS`/`BCRS` (`TCG` $\leftrightarrow$ `TCB`), DE440, 38-MSP `TT(PSR)` | $10$-yr galactic clock stability $\sigma/T = 1.922\times 10^{-16}$ ($60.7\,\mathrm{ns}$) |
| **Layer 2** | Cosmological bridge | Lorentz boost ($v_{\odot-\mathrm{CMB}} = 369.82\,\mathrm{km\,s^{-1}}$), FLRW $t(z)/\eta(z)$ with $\Omega_r$, CMB $T_0$ anchor | Cosmic time axis & dipole anomaly uncertainty ($\Delta\boldsymbol{\beta}_{\mathrm{frame}}$) |
| **Layer 3** | Planetary & cultural projection | Meeus 24-term solar longitude ($\lambda_\odot$), epoch-consistent $\Delta T$, Dershowitz–Reingold `R.D.` | Seasonal epochs, Kepler asymmetry & arithmetic calendar drift |

---

## Repository Structure

```text
physicist-universal-calendar/
├── README.md
├── LICENSE
├── requirements.txt
├── run_all.sh
├── .gitignore
├── src/
│   ├── pta_noise_budget.py      # Layer 1: 38-MSP GLS covariance & 3x3 Fisher mode separation
│   ├── metric_transforms.py     # Layers 0-2: FNC/CFC, IAU 2000, FLRW & CMB dipole budget
│   └── planetary_projection.py  # Layer 3: Meeus equinoxes, Delta T & R.D. calendar drift
├── tests/
│   └── verify_all.py            # Independent verification suite (25 automated checks)
├── data/
│   ├── pta_fisher_summary.csv
│   ├── layer0_2_transform_summary.csv
│   └── layer3_calendar_projection.csv
├── figures/
│   ├── pta_network_scaling.png
│   ├── pulsar_noise_breakdown.png
│   ├── metric_clock_hierarchy.png
│   ├── flrw_cosmic_time_dipole.png
│   ├── tropical_year_calendar_drift.png
│   └── earth_rotation_delta_t.png
└── paper/
    ├── physicist_universal_calendar_en.tex
    └── physicist_universal_calendar_en.pdf
```

---

## Quick Start (Ubuntu / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run all numerical modules, independent verification tests, and LaTeX build
bash run_all.sh
```

Or run individual modules and verification tests directly:

```bash
python3 src/pta_noise_budget.py
python3 src/metric_transforms.py
python3 src/planetary_projection.py
python3 tests/verify_all.py
```

### Compiling the LaTeX Manuscript

Requires a standard TeX Live installation (`pdflatex`, `amsmath`, `booktabs`, `geometry`, `hyperref`):

```bash
cd paper
pdflatex physicist_universal_calendar_en.tex
pdflatex physicist_universal_calendar_en.tex
```

---

## Scope, Limitations & AI-Assisted Workflow

- **Project Status:** This repository is an independent exploratory study and computational prototype, not a peer-reviewed journal publication.
- **Layer 1 (Synthetic PTA Model):** The 38-pulsar `TT(PSR)` network in `src/pta_noise_budget.py` is a parametric Monte Carlo + Fisher simulation grounded in published noise budgets (Hobbs et al., EPTA, LOFAR), rather than a fit to raw radio-telescope `.tim`/`.par` TOA files.
- **Layer 3 (Analytical Ephemerides):** Seasonal epochs and Earth rotation offsets use Jean Meeus's 24-term analytical series and quadratic $\Delta T$ benchmarks rather than direct binary JPL DE440/DE441 kernel evaluation.
- **AI Assistance Disclosure:** Generative AI tools were used as collaborative assistants for literature organization, Python/Matplotlib implementation, and LaTeX drafting/editing. Problem framing, architectural decisions, bug auditing, and independent numerical verification (`tests/verify_all.py`) were directed and reviewed by the author.
