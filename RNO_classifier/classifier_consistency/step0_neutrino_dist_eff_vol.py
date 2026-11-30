#!/usr/bin/env python3
"""
Generate NuRadioMC input event lists.

Modes:
  veff  - loop over energies (decade increments), energy-dependent volumes and file counts
  nu    - spectrum-weighted generation, single volume config
  noise - noise events (energy not important)
"""

from __future__ import absolute_import, division, print_function
import argparse
import yaml
import sys
import os
from pathlib import Path
from multiprocessing import Pool

# ── Thread throttling (set before any numpy/scipy imports) ────────────────────
os.environ.setdefault("OMP_NUM_THREADS",       "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS",  "1")
os.environ.setdefault("MKL_NUM_THREADS",       "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS",   "1")

from NuRadioReco.utilities import units
from NuRadioMC.EvtGen.generator import generate_eventlist_cylinder

# ── Top-level output directory ────────────────────────────────────────────────
# This is now provided via the --base-dir command line argument.


# ── Config for veff mode ──────────────────────────────────────────────────────
#VEFF_LOG10_ENERGIES = [16, 17, 18, 19, 20]
VEFF_LOG10_ENERGIES = [16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 20.5]
#VEFF_LOG10_ENERGIES = [17, 17.5, 18]
VEFF_CONFIG = {
    16:   dict(r_km=3.0,  n_files=500,  n_events=40_000),
    16.5: dict(r_km=4.0,  n_files=500,  n_events=40_000),
    17:   dict(r_km=4.0,  n_files=100,  n_events=20_000),
    17.5: dict(r_km=5.5,  n_files=100,  n_events=20_000),
    18:   dict(r_km=5.5,  n_files=100,  n_events=20_000),
    18.5: dict(r_km=7.0,  n_files=100,  n_events=20_000),
    19:   dict(r_km=7.0,  n_files=100,  n_events=10_000),
    19.5: dict(r_km=10.0, n_files=100,  n_events=10_000),
    20:   dict(r_km=10.0, n_files=100,  n_events=10_000),
    20.5: dict(r_km=12.0, n_files=100,   n_events=5_000),
    21:   dict(r_km=12.0, n_files=100,   n_events=5_000),
}
VEFF_CONFIG_TEST = {
    16:   dict(r_km=3.0,  n_files=1,  n_events=20_000/500),
    16.5: dict(r_km=4.0,  n_files=1,  n_events=20_000/500),
    17:   dict(r_km=4.0,  n_files=1,  n_events=10_000/100),
    17.5: dict(r_km=5.5,  n_files=1,  n_events=10_000/100),
    18:   dict(r_km=5.5,  n_files=1,  n_events=10_000/100),
    18.5: dict(r_km=7.0,  n_files=1,  n_events=10_000/100),
    19:   dict(r_km=7.0,  n_files=1,  n_events=10_000/100),
    19.5: dict(r_km=10.0, n_files=1,  n_events=10_000/100),
    20:   dict(r_km=10.0, n_files=1,  n_events=10_000/100),
    20.5: dict(r_km=12.0, n_files=1,   n_events=5_000/100),
    21:   dict(r_km=12.0, n_files=1,   n_events=5_000/100),
}
VEFF_CONFIG_EXTRA_16 = {
    16:   dict(r_km=3.0,  n_files=500,  n_events=30_000),
    16.5: dict(r_km=4.0,  n_files=500,  n_events=30_000),
}
VEFF_CONFIG_EXTRA_17_18 = {
    17:   dict(r_km=4.0,  n_files=100,  n_events=20_000),
    17.5: dict(r_km=5.5,  n_files=100,  n_events=20_000),
    18:   dict(r_km=5.5,  n_files=100,  n_events=20_000),
}

# ── Config for nu (spectrum) mode ─────────────────────────────────────────────
NU_CONFIG = dict(
    r_km        = 3.0,
    n_files     = 100,
    n_events    = 10_000,
    log10_e_min = float(16),
    log10_e_max = float(21),
    spectrum    = "GZK-1",
)

# ── Config for noise mode ─────────────────────────────────────────────────────
NOISE_CONFIG = dict(
    r_km     = 0.1,
    n_files  = 100,
    n_events = 4_000,
)

# ── Shared geometry ───────────────────────────────────────────────────────────
Z_MIN = -2.7 * units.km
Z_MAX =  0.0 * units.km


def make_volume(r_km):
    return {
        'fiducial_zmin': Z_MIN,
        'fiducial_zmax': Z_MAX,
        'fiducial_rmin': 0 * units.km,
        'fiducial_rmax': r_km * units.km,
    }


# ── Per-file worker functions ─────────────────────────────────────────────────

def _gen_veff(args):
    log10e, i, fname = args
    cfg    = VEFF_CONFIG[log10e]
    energy = 10**float(log10e) * units.eV
    volume = make_volume(cfg['r_km'])
    generate_eventlist_cylinder(fname, cfg['n_events'], energy, energy, volume, seed=i)

def _gen_nu(args):
    fname, i = args
    cfg    = NU_CONFIG
    volume = make_volume(cfg['r_km'])
    e_min  = 10**cfg['log10_e_min'] * units.eV
    e_max  = 10**cfg['log10_e_max'] * units.eV
    generate_eventlist_cylinder(fname, cfg['n_events'], e_min, e_max, volume, seed=i)

def _gen_noise(args):
    fname, i = args
    cfg    = NOISE_CONFIG
    volume = make_volume(cfg['r_km'])
    e_min  = 1e15 * units.eV
    e_max  = 1e21 * units.eV
    generate_eventlist_cylinder(fname, cfg['n_events'], e_min, e_max, volume, seed=i)


# ── Mode runners ──────────────────────────────────────────────────────────────

def run_veff(n_jobs, start_index, base_dir):
    step_dir = os.path.join(base_dir, "classifier_consistency", "neutrinos", "veff")
    tasks = []
    for log10e in VEFF_LOG10_ENERGIES:
        cfg     = VEFF_CONFIG_TEST[log10e] if args.test else VEFF_CONFIG[log10e]
        out_dir = os.path.join(step_dir, f"1e{log10e}")
        os.makedirs(out_dir, exist_ok=True)
        for i in range(start_index, start_index + cfg['n_files']):
            fname = os.path.join(out_dir, f"1e{log10e}_f{i:06d}.hdf5")
            tasks.append((log10e, i, fname))
    with Pool(n_jobs) as pool:
        pool.map(_gen_veff, tasks)


def run_nu(n_jobs, start_index, base_dir):
    cfg     = NU_CONFIG
    out_dir = os.path.join(base_dir, "classifier_consistency", "neutrinos", "nu")
    os.makedirs(out_dir, exist_ok=True)
    tasks = [(os.path.join(out_dir, f"nu_f{i:06d}.hdf5"), i)
             for i in range(start_index, start_index + cfg['n_files'])]
    with Pool(n_jobs) as pool:
        pool.map(_gen_nu, tasks)


def run_noise(n_jobs, start_index, base_dir):
    cfg     = NOISE_CONFIG
    out_dir = os.path.join(base_dir, "classifier_consistency", "neutrinos", "noise")
    os.makedirs(out_dir, exist_ok=True)
    tasks = [(os.path.join(out_dir, f"noise_f{i:06d}.hdf5"), i)
             for i in range(start_index, start_index + cfg['n_files'])]
    with Pool(n_jobs) as pool:
        pool.map(_gen_noise, tasks)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Generate NuRadioMC input event lists.")
    p.add_argument('--data-dir', type=str,
                   help="Top-level data directory")
    p.add_argument('--test', action='store_true',
                    help="One file per energy.")
    p.add_argument('--jobs', type=int, default=1,
                   help="Number of parallel worker processes (default: 1)")
    p.add_argument('--start-index', type=int, default=100000,
                   help="Starting file index, also used as seed base (default: 100000 in order to offset seed index from trained neutrinos and noise)")
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_veff(args.jobs, args.start_index, args.data_dir)
    script_dir = Path(__file__).parent.resolve()
    with open(script_dir / 'user_config.yaml', "w", encoding='UTF-8') as f:
        f.write('# Please indicate where you want your data directory to be stored and your python path\n')
        yaml.dump({'data_dir' : args.data_dir},    f)
        yaml.dump({'python_path': sys.executable}, f)