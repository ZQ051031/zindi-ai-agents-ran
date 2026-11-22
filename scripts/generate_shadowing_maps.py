#!/usr/bin/env python3
"""Generate spatially correlated shadow-fading maps in the .mat format Giulia reads.

The official maps (scripts/download_shadowing_files.py in OpenGiuliaSLS) are served only
inside the UPV network. This is a NumPy port of OpenGiuliaSLS/shadowing/
shadow_fading_map_generator.m: same file names, keys, exponential autocorrelation
exp(-d/d_corr), per-sigma common map with 0.5 cross-correlation. The random field is drawn
with circulant embedding (FFT) instead of MATLAB's sequential Cholesky recursion, so values
differ from the official files; statistics (sigma, decorrelation distance) match.
"""
import argparse
import os

import numpy as np
import scipy.io as sio

# (sigma_dB, autocorrelation_m) pairs referenced by giulia/channel/shadowing_maps.py
DEFAULT_PAIRS = [(4, 37), (6, 50), (4, 10), (7.82, 13), (3, 10), (4, 13), (7, 7), (8, 50),
                 (2, 10), (8, 13)]


def _fname(sigma, corr):
    return f"G_shadowing_map_sigma_{str(sigma).replace('.', '_')}_std_{str(corr).replace('.', '_')}.mat"


def correlated_field(n, resolution_m, corr_m, rng, count):
    """`count` unit-variance n x n Gaussian fields with covariance exp(-d/corr_m)."""
    m = 2 * n
    idx = np.minimum(np.arange(m), m - np.arange(m)) * resolution_m
    d = np.hypot(idx[:, None], idx[None, :])
    eig = np.fft.fft2(np.exp(-d / corr_m)).real
    sqrt_eig = np.sqrt(np.clip(eig, 0, None) / (m * m))
    out = np.empty((n, n, count), dtype=np.float32)
    for k in range(count):
        w = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
        f = np.fft.fft2(sqrt_eig * w).real[:n, :n]
        out[:, :, k] = (f - f.mean()) / f.std()
    return out


def generate(out_dir, maps_per_sigma=19, size_m=3000, resolution_m=4, seed=1, pairs=DEFAULT_PAIRS,
             overwrite=False):
    os.makedirs(out_dir, exist_ok=True)
    n = int(size_m // resolution_m) + 1
    written = []
    for i, (sigma, corr) in enumerate(pairs):
        path = os.path.join(out_dir, _fname(sigma, corr))
        if os.path.exists(path) and not overwrite:
            continue
        rng = np.random.default_rng(seed * 1000 + i)
        fields = correlated_field(n, resolution_m, corr, rng, maps_per_sigma + 1)
        common, indep = fields[:, :, :1], fields[:, :, 1:]
        cross = 0.5
        g = sigma * (cross * np.sqrt(2) * common + (1 - cross) * np.sqrt(2) * indep)
        sio.savemat(path, {
            "G_shadow_map_dB": np.round(g, 2).astype(np.float32),
            "scenario_resolution_m": np.array([[resolution_m]], dtype=float),
            "scenario_offset_m": np.array([[-size_m / 2, -size_m / 2]], dtype=float),
            "number_of_maps_per_sigma": np.array([[maps_per_sigma]], dtype=np.int64),
            "sigma_shadow_dB": np.array([[sigma]], dtype=float),
            "autocorrelation_m": np.array([[corr]], dtype=float),
            "crosscorelation": np.array([[cross]], dtype=float),
        }, do_compression=True)
        written.append(path)
    return written


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.environ.get("SHADOWING_FILES", "third_party/shadowing"))
    p.add_argument("--maps-per-sigma", type=int, default=19)
    p.add_argument("--size-m", type=float, default=3000)
    p.add_argument("--resolution-m", type=float, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    for f in generate(a.out, a.maps_per_sigma, a.size_m, a.resolution_m, a.seed, overwrite=a.overwrite):
        print("wrote", f)
