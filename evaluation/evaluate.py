"""
evaluate.py
-----------
Quantitative evaluation of generated vs real radar frames.

Metrics
-------
1. MMD  (Maximum Mean Discrepancy)
   Statistical test: are two distributions the same?
   Uses an RBF kernel. Low MMD → generated ≈ real.

2. KL divergence (histogram-based, per feature)
   Bins each feature separately, compares distributions.

3. Physical plausibility checks
   - Range     : all detections ≤ sensor max range
   - Azimuth   : all detections within ±FOV
   - Doppler   : within physically plausible speed limit
   - RCS       : within typical automotive RCS bounds

Usage:
  python evaluate.py --run_dir runs/20240101_120000
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).parent))

from data.radar_simulator import RadarDataset
from models.vae import BetaVAE


# ─────────────────────────────────────────────
#  MMD
# ─────────────────────────────────────────────

def rbf_kernel(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """
    RBF (Gaussian) kernel K(x, y) = exp(-||x-y||² / (2σ²))
    x: (n, d),  y: (m, d)
    returns: (n, m)
    """
    xx = (x ** 2).sum(1, keepdim=True)       # (n, 1)
    yy = (y ** 2).sum(1, keepdim=True)       # (m, 1)
    xy = x @ y.T                              # (n, m)
    dists = xx + yy.T - 2 * xy
    return torch.exp(-dists / (2 * sigma ** 2))


def mmd(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> float:
    """
    Unbiased MMD² between sample sets x and y.
    Lower is better; 0 means indistinguishable distributions.

    MMD² = E[K(x,x')] - 2·E[K(x,y)] + E[K(y,y')]
    """
    kxx = rbf_kernel(x, x, sigma)
    kyy = rbf_kernel(y, y, sigma)
    kxy = rbf_kernel(x, y, sigma)

    n, m = x.size(0), y.size(0)
    # Remove diagonal (self-comparisons) for unbiased estimate
    kxx_off = (kxx.sum() - kxx.trace()) / (n * (n - 1))
    kyy_off = (kyy.sum() - kyy.trace()) / (m * (m - 1))
    kxy_mean = kxy.mean()

    return float(kxx_off - 2 * kxy_mean + kyy_off)


# ─────────────────────────────────────────────
#  KL divergence (histogram)
# ─────────────────────────────────────────────

def histogram_kl(
    p_samples: np.ndarray,
    q_samples: np.ndarray,
    n_bins: int = 50,
    eps: float = 1e-8,
) -> float:
    """
    KL(P || Q) estimated from samples via histograms.
    Both arrays are 1-D.
    """
    lo = min(p_samples.min(), q_samples.min())
    hi = max(p_samples.max(), q_samples.max())
    bins = np.linspace(lo, hi, n_bins + 1)

    p_hist, _ = np.histogram(p_samples, bins=bins, density=True)
    q_hist, _ = np.histogram(q_samples, bins=bins, density=True)

    p_hist = p_hist + eps
    q_hist = q_hist + eps
    p_hist = p_hist / p_hist.sum()
    q_hist = q_hist / q_hist.sum()

    return float(np.sum(p_hist * np.log(p_hist / q_hist)))


# ─────────────────────────────────────────────
#  Physical plausibility
# ─────────────────────────────────────────────

PHYSICAL_BOUNDS = {
    # feature_idx: (min, max, name, unit)
    0: (-5.0,  110.0,  "range",     "m"),
    1: (-1.2,  1.2,    "azimuth",   "rad"),
    2: (-0.25, 0.25,   "elevation", "rad"),
    3: (-60.0, 60.0,   "doppler",   "m/s"),
    4: (-5.0,  40.0,   "rcs",       "dBsm"),
}

FEATURE_NAMES = ["range", "azimuth", "elevation", "doppler", "rcs"]


def physical_plausibility(
    frames: np.ndarray,   # (N, max_points, 5), denormalised
    verbose: bool = True,
) -> dict:
    """
    Check fraction of detections that violate physical sensor bounds.
    Returns dict: feature_name → violation_rate (0=perfect, 1=all violated)
    """
    results = {}
    # Flatten: only real detections (range > 0.5)
    N, P, F = frames.shape
    flat = frames.reshape(-1, F)
    real_mask = flat[:, 0] > 0.5
    real = flat[real_mask]

    for feat_idx, (lo, hi, name, unit) in PHYSICAL_BOUNDS.items():
        vals = real[:, feat_idx]
        violations = ((vals < lo) | (vals > hi)).sum()
        rate = violations / len(vals)
        results[name] = float(rate)
        if verbose:
            print(f"  {name:12s}: {rate*100:5.2f}% out of bounds  "
                  f"(expected [{lo:.1f}, {hi:.1f}] {unit})")

    return results


# ─────────────────────────────────────────────
#  Full evaluation report
# ─────────────────────────────────────────────

def evaluate(
    real_frames:  np.ndarray,   # (N, max_points, 5)  denormalised
    gen_frames:   np.ndarray,   # (M, max_points, 5)  denormalised
    n_mmd_samples: int = 500,
) -> dict:
    """
    Run all metrics and return a summary dict.
    """
    print("\n" + "="*60)
    print(" EVALUATION REPORT")
    print("="*60)

    # ── Flatten to 1-D feature arrays (real detections only) ──
    def get_real_pts(frames):
        flat = frames.reshape(-1, 5)
        mask = flat[:, 0] > 0.5
        return flat[mask]

    real_pts = get_real_pts(real_frames)   # (M_real, 5)
    gen_pts  = get_real_pts(gen_frames)    # (M_gen,  5)

    # Sample subset for MMD (full set can be huge)
    def subsample(arr, n):
        idx = np.random.choice(len(arr), min(n, len(arr)), replace=False)
        return arr[idx]

    r_sub = torch.tensor(subsample(real_pts, n_mmd_samples), dtype=torch.float32)
    g_sub = torch.tensor(subsample(gen_pts,  n_mmd_samples), dtype=torch.float32)

    # ── MMD (multi-scale) ─────────────────────────────────────
    print("\n[1] Maximum Mean Discrepancy (lower = better)")
    mmd_scores = {}
    for sigma in [0.1, 0.5, 1.0, 2.0]:
        score = mmd(r_sub, g_sub, sigma=sigma)
        mmd_scores[f"sigma_{sigma}"] = score
        print(f"  σ={sigma:4.1f} → MMD² = {score:.6f}")

    # ── Per-feature KL divergence ─────────────────────────────
    print("\n[2] Per-feature KL divergence (lower = better)")
    kl_scores = {}
    for i, name in enumerate(FEATURE_NAMES):
        kl = histogram_kl(real_pts[:, i], gen_pts[:, i])
        kl_scores[name] = kl
        print(f"  {name:12s}: KL = {kl:.4f}")

    # ── Physical plausibility ─────────────────────────────────
    print("\n[3] Physical plausibility (violation rate, lower = better)")
    phys = physical_plausibility(gen_frames, verbose=True)

    # ── Summary ───────────────────────────────────────────────
    avg_kl  = np.mean(list(kl_scores.values()))
    avg_phys = np.mean(list(phys.values()))
    print(f"\n{'─'*40}")
    print(f"  Average KL       : {avg_kl:.4f}")
    print(f"  Avg violation    : {avg_phys*100:.2f}%")
    print(f"  MMD² (σ=1.0)    : {mmd_scores['sigma_1.0']:.6f}")
    print("="*60 + "\n")

    return {
        "mmd":              mmd_scores,
        "kl_per_feature":   kl_scores,
        "avg_kl":           avg_kl,
        "phys_violations":  phys,
        "avg_violation_rate": avg_phys,
        "n_real_pts":       len(real_pts),
        "n_gen_pts":        len(gen_pts),
    }


# ─────────────────────────────────────────────
#  CLI entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True, help="path to training run dir")
    parser.add_argument("--n_gen",   type=int, default=500,   help="frames to generate")
    parser.add_argument("--n_real",  type=int, default=500,   help="real frames to compare")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cfg     = json.loads((run_dir / "config.json").read_text())

    device = torch.device("cpu")

    # Load dataset
    ds = RadarDataset(
        n_frames=args.n_real,
        max_points=cfg["max_points"],
        seed=cfg["seed"] + 1,   # different seed than training
        normalize=False,
    )

    # Load model
    model = BetaVAE(
        input_dim=cfg["max_points"] * 5,
        latent_dim=cfg["latent_dim"],
        hidden_dims=tuple(cfg["hidden"]),
        beta=cfg["beta"],
    ).to(device)

    ckpt = torch.load(run_dir / "checkpoints" / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded model from epoch {ckpt['epoch']}, val_loss={ckpt['val_loss']:.5f}")

    # Real frames
    real_frames = ds.data[:args.n_real]   # (N, max_points, 5) already denormalised

    # Generated frames (sample from prior)
    gen_raw = model.sample(args.n_gen, device=str(device))           # (N, max_points*5)
    gen_raw = gen_raw.reshape(args.n_gen, cfg["max_points"], 5).numpy()
    gen_frames = ds.denormalize(torch.tensor(gen_raw)).numpy() if hasattr(ds, "denormalize") else gen_raw

    results = evaluate(real_frames, gen_frames)

    out_path = run_dir / "eval_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved → {out_path}")


if __name__ == "__main__":
    main()
