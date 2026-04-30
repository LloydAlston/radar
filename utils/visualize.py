"""
visualize.py
------------
All plotting utilities for the radar VAE project.

Functions
---------
plot_radar_frame        : polar plot of one frame
plot_frame_grid         : grid of multiple frames side-by-side
plot_training_curves    : loss curves from metrics.csv
plot_feature_histograms : real vs generated distribution comparison
plot_latent_space       : 2-D PCA of latent vectors
plot_interpolation      : strip of interpolated frames
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")        # headless — works in notebooks and scripts
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from pathlib import Path
from typing import Optional


# ─────────────────────────────────────────────
#  Style
# ─────────────────────────────────────────────

FEATURE_NAMES  = ["range (m)", "azimuth (rad)", "elevation (rad)", "doppler (m/s)", "rcs (dBsm)"]
CMAP_DOPPLER   = "coolwarm"
CMAP_RCS       = "viridis"
STYLE = {
    "real":  {"color": "#1a6faf", "alpha": 0.7, "label": "real"},
    "gen":   {"color": "#e05c2a", "alpha": 0.7, "label": "generated"},
}


def _polar_scatter(ax, frame: np.ndarray, title: str = "", cmap: str = CMAP_DOPPLER):
    """
    Draw one radar frame on a polar axis.
    frame: (max_points, 5)  [range, az, el, doppler, rcs]
    Doppler encodes point colour.
    """
    mask = frame[:, 0] > 0.1   # non-padded points
    r    = frame[mask, 0]
    az   = frame[mask, 1]
    dop  = frame[mask, 3]
    rcs  = frame[mask, 4]

    if len(r) == 0:
        ax.set_title(title, fontsize=8)
        return

    # Scale point size by RCS
    sizes = np.clip((rcs - rcs.min()) / (rcs.ptp() + 1e-6) * 40 + 5, 5, 45)
    norm  = Normalize(vmin=dop.min(), vmax=dop.max())
    colors = plt.get_cmap(cmap)(norm(dop))

    ax.scatter(az, r, c=colors, s=sizes, alpha=0.8, linewidths=0)
    ax.set_rmax(100)
    ax.set_theta_zero_location("N")
    ax.set_title(title, fontsize=8, pad=3)


def plot_radar_frame(
    frame: np.ndarray,
    title: str = "Radar frame",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Polar plot of one radar frame."""
    fig = plt.figure(figsize=(5, 5))
    ax  = fig.add_subplot(111, projection="polar")
    _polar_scatter(ax, frame, title)
    sm = plt.cm.ScalarMappable(cmap=CMAP_DOPPLER)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.12, shrink=0.7)
    cbar.set_label("Doppler (m/s)", fontsize=8)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_frame_grid(
    real_frames: np.ndarray,
    gen_frames:  np.ndarray,
    n: int = 4,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Side-by-side grid: top row = real, bottom row = generated.
    n : number of columns
    """
    fig = plt.figure(figsize=(n * 3.2, 6.5))
    gs  = gridspec.GridSpec(2, n, figure=fig, hspace=0.4, wspace=0.35)

    for col in range(n):
        for row, (frames, tag) in enumerate([(real_frames, "real"), (gen_frames, "generated")]):
            ax = fig.add_subplot(gs[row, col], projection="polar")
            idx = np.random.randint(0, len(frames))
            _polar_scatter(ax, frames[idx], title=f"{tag} #{idx}")

    fig.suptitle("Real vs Generated Radar Frames", fontsize=12, y=1.01)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_training_curves(
    csv_path: str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot train/val loss, recon, and KL from metrics.csv."""
    import csv
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) if k != "lr" else v for k, v in row.items()})

    epochs      = [r["epoch"]      for r in rows]
    train_loss  = [r["train_loss"] for r in rows]
    val_loss    = [r["val_loss"]   for r in rows]
    train_recon = [r["train_recon"]for r in rows]
    val_recon   = [r["val_recon"]  for r in rows]
    train_kl    = [r["train_kl"]   for r in rows]
    val_kl      = [r["val_kl"]     for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    for ax, (tr, va, name) in zip(axes, [
        (train_loss,  val_loss,  "Total Loss"),
        (train_recon, val_recon, "Reconstruction Loss"),
        (train_kl,    val_kl,    "KL Loss"),
    ]):
        ax.plot(epochs, tr, label="train", color="#1a6faf")
        ax.plot(epochs, va, label="val",   color="#e05c2a", linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(name)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_feature_histograms(
    real_frames: np.ndarray,   # (N, P, 5)
    gen_frames:  np.ndarray,   # (M, P, 5)
    n_bins: int = 60,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    5-panel histogram: real (blue) vs generated (orange) for each feature.
    Only non-padded (range > 0) points included.
    """
    def valid_pts(frames):
        flat = frames.reshape(-1, 5)
        return flat[flat[:, 0] > 0.1]

    real_pts = valid_pts(real_frames)
    gen_pts  = valid_pts(gen_frames)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
    for i, (ax, name) in enumerate(zip(axes, FEATURE_NAMES)):
        lo = min(real_pts[:, i].min(), gen_pts[:, i].min())
        hi = max(real_pts[:, i].max(), gen_pts[:, i].max())
        bins = np.linspace(lo, hi, n_bins)

        ax.hist(real_pts[:, i], bins=bins, alpha=0.6, color="#1a6faf", label="real",      density=True)
        ax.hist(gen_pts[:, i],  bins=bins, alpha=0.6, color="#e05c2a", label="generated", density=True)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("value")
        ax.set_ylabel("density" if i == 0 else "")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Feature Distributions: Real vs Generated", fontsize=11, y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_latent_space(
    latent_vecs: np.ndarray,   # (N, latent_dim)
    labels:      Optional[np.ndarray] = None,   # (N,) integer class labels
    save_path:   Optional[str] = None,
) -> plt.Figure:
    """
    PCA projection of latent vectors to 2-D.
    """
    from sklearn.decomposition import PCA
    pca  = PCA(n_components=2)
    z2d  = pca.fit_transform(latent_vecs)
    var  = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(6, 5))
    if labels is not None:
        scatter = ax.scatter(z2d[:, 0], z2d[:, 1], c=labels, cmap="tab10", alpha=0.6, s=12)
        fig.colorbar(scatter, ax=ax, label="scene type")
    else:
        ax.scatter(z2d[:, 0], z2d[:, 1], alpha=0.4, s=12, color="#1a6faf")

    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]*100:.1f}%)")
    ax.set_title("Latent Space (PCA)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_interpolation(
    interp_frames: np.ndarray,   # (steps, max_points*5) or (steps, max_points, 5)
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot a row of radar frames showing latent-space interpolation.
    """
    if interp_frames.ndim == 2:
        max_pts = interp_frames.shape[1] // 5
        interp_frames = interp_frames.reshape(-1, max_pts, 5)

    steps = len(interp_frames)
    fig = plt.figure(figsize=(steps * 2.8, 3.0))
    gs  = gridspec.GridSpec(1, steps, figure=fig, wspace=0.3)

    for i in range(steps):
        ax = fig.add_subplot(gs[0, i], projection="polar")
        alpha_label = f"α={i/(steps-1):.2f}" if steps > 1 else "α=0"
        _polar_scatter(ax, interp_frames[i], title=alpha_label)

    fig.suptitle("Latent Space Interpolation  (A → B)", fontsize=10, y=1.05)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    # Quick visual smoke-test
    from data.radar_simulator import RadarDataset
    ds = RadarDataset(n_frames=20, max_points=64, seed=0, normalize=False)
    frame = ds.data[0]
    fig = plot_radar_frame(frame, title="Sample Frame")
    fig.savefig("/tmp/test_frame.png", dpi=100)
    print("Saved /tmp/test_frame.png")
