"""
train.py
--------
Training loop for the β-VAE radar point cloud model.

Usage:
  python train.py                         # default config
  python train.py --beta 4 --latent 32   # custom β and latent dim
  python train.py --epochs 100 --lr 3e-4

Outputs (in ./runs/<run_id>/):
  - checkpoints/best.pt       best model by val loss
  - checkpoints/last.pt       last epoch
  - metrics.csv               per-epoch train/val losses
  - config.json               full config snapshot
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# local imports
import sys
sys.path.insert(0, str(Path(__file__).parent))

from data.radar_simulator import RadarDataset
from models.vae import BetaVAE


# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────

def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train β-VAE on synthetic radar data")
    # data
    p.add_argument("--n_frames",   type=int,   default=5000,  help="training frames")
    p.add_argument("--max_points", type=int,   default=64,    help="points per frame")
    p.add_argument("--seed",       type=int,   default=42)

    # model
    p.add_argument("--latent_dim", type=int,   default=16,    help="latent space dim")
    p.add_argument("--beta",       type=float, default=2.0,   help="KL weight β")
    p.add_argument("--hidden",     type=int,   nargs="+", default=[256, 128, 64])
    p.add_argument("--dropout",    type=float, default=0.1)

    # training
    p.add_argument("--epochs",     type=int,   default=50)
    p.add_argument("--batch_size", type=int,   default=128)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--val_frac",   type=float, default=0.1)
    p.add_argument("--patience",   type=int,   default=10,    help="early stopping patience")

    # I/O
    p.add_argument("--run_dir",    type=str,   default="runs")
    p.add_argument("--device",     type=str,   default="auto")

    return p.parse_args()


# ─────────────────────────────────────────────
#  One epoch
# ─────────────────────────────────────────────

def run_epoch(
    model:      BetaVAE,
    loader:     DataLoader,
    optimizer:  torch.optim.Optimizer | None,
    device:     torch.device,
    train:      bool,
) -> dict:
    model.train(train)
    totals = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    n = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            x = batch.to(device)                        # (B, max_points, 5)
            x_hat, mu, log_var = model(x)
            total, recon, kl   = model.loss(x, x_hat, mu, log_var)

            if train:
                optimizer.zero_grad()
                total.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            bs = x.size(0)
            totals["loss"]  += total.item() * bs
            totals["recon"] += recon.item() * bs
            totals["kl"]    += kl.item()    * bs
            n += bs

    return {k: v / n for k, v in totals.items()}


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    args = get_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[device] {device}")

    # Run directory
    run_id  = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.run_dir) / run_id
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    # Save config
    cfg = vars(args)
    cfg["run_id"] = run_id
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[run]    {run_dir}")

    # Dataset
    torch.manual_seed(args.seed)
    full_ds = RadarDataset(
        n_frames=args.n_frames,
        max_points=args.max_points,
        seed=args.seed,
        normalize=True,
    )
    n_val  = int(len(full_ds) * args.val_frac)
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)
    print(f"[data]   train={n_train}  val={n_val}")

    # Model
    input_dim = args.max_points * 5
    model = BetaVAE(
        input_dim=input_dim,
        latent_dim=args.latent_dim,
        hidden_dims=tuple(args.hidden),
        beta=args.beta,
        dropout=args.dropout,
    ).to(device)
    print(f"[model]  params={model.count_parameters():,}  β={args.beta}  z={args.latent_dim}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # CSV logger
    csv_path = run_dir / "metrics.csv"
    csv_file = open(csv_path, "w", newline="")
    writer   = csv.DictWriter(csv_file, fieldnames=["epoch","train_loss","train_recon","train_kl","val_loss","val_recon","val_kl","lr"])
    writer.writeheader()

    best_val   = float("inf")
    no_improve = 0

    # Training loop
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_m = run_epoch(model, train_loader, optimizer, device, train=True)
        val_m   = run_epoch(model, val_loader,   None,      device, train=False)
        scheduler.step()

        lr_now = scheduler.get_last_lr()[0]
        elapsed = time.time() - t0

        row = {
            "epoch":       epoch,
            "train_loss":  round(train_m["loss"],  5),
            "train_recon": round(train_m["recon"],  5),
            "train_kl":    round(train_m["kl"],    5),
            "val_loss":    round(val_m["loss"],    5),
            "val_recon":   round(val_m["recon"],    5),
            "val_kl":      round(val_m["kl"],      5),
            "lr":          f"{lr_now:.2e}",
        }
        writer.writerow(row)
        csv_file.flush()

        flag = ""
        if val_m["loss"] < best_val:
            best_val   = val_m["loss"]
            no_improve = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_loss": best_val}, ckpt_dir / "best.pt")
            flag = "  ✓ best"
        else:
            no_improve += 1

        print(
            f"[{epoch:3d}/{args.epochs}]  "
            f"train={train_m['loss']:.4f}  val={val_m['loss']:.4f}  "
            f"recon={val_m['recon']:.4f}  kl={val_m['kl']:.4f}  "
            f"({elapsed:.1f}s){flag}"
        )

        if no_improve >= args.patience:
            print(f"[early stop] no improvement for {args.patience} epochs")
            break

    csv_file.close()
    torch.save({"epoch": epoch, "model_state": model.state_dict()}, ckpt_dir / "last.pt")
    print(f"\n[done]  best val loss={best_val:.5f}")
    print(f"        checkpoints → {ckpt_dir}")
    print(f"        metrics     → {csv_path}")


if __name__ == "__main__":
    main()
