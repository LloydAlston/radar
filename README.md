# radar-point-cloud-vae

Synthetic automotive radar point cloud generation using a β-Variational Autoencoder (β-VAE).

This project demonstrates how generative models can produce physically plausible radar data without requiring real sensor recordings — useful for data augmentation, sensor simulation, and testing perception algorithms.

---

## What it does

- **Simulates** structured automotive radar scenes (highway, urban, parking) as point clouds in `(range, azimuth, elevation, Doppler, RCS)` space
- **Trains** a β-VAE to learn the distribution of radar frames and generate new samples from a compact latent code
- **Evaluates** generated data against real data using MMD, per-feature KL divergence, and physical plausibility checks
- **Demonstrates** latent-space interpolation: smoothly morphing between two different scenes through the learned representation
- **Extends** with a mini DDPM diffusion model trained in latent space

---

## Project structure

```
radar-point-cloud-vae/
│
├── data/
│   └── radar_simulator.py      # Synthetic radar scene generator + PyTorch Dataset
│
├── models/
│   └── vae.py                  # β-VAE: Encoder, Decoder, loss, interpolation
│
├── evaluation/
│   └── evaluate.py             # MMD, histogram KL, physical plausibility checks
│
├── utils/
│   └── visualize.py            # Polar plots, histograms, latent space, interpolation
│
├── notebooks/
│   └── radar_vae_demo.ipynb    # End-to-end walkthrough (recommended starting point)
│
├── train.py                    # CLI training script
├── requirements.txt
└── README.md
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the notebook

```bash
cd notebooks
jupyter notebook radar_vae_demo.ipynb
```

This runs the full pipeline in one place — data generation, training, evaluation, and interpolation.

### 3. Or use the CLI training script

```bash
# default config
python train.py

# custom β and latent dim
python train.py --beta 4.0 --latent_dim 32 --epochs 100

# see all options
python train.py --help
```

Checkpoints and metrics are saved to `runs/<timestamp>/`.

### 4. Evaluate a trained run

```bash
python evaluation/evaluate.py --run_dir runs/20240101_120000
```

---

## Radar point representation

Each detection is a 5-dimensional vector:

| Feature | Symbol | Unit | Range |
|---------|--------|------|-------|
| Range | r | m | 0 – 100 |
| Azimuth | φ | rad | –π/3 – π/3 |
| Elevation | θ | rad | ≈ 0 (2-D radar) |
| Doppler | v_r | m/s | –60 – 60 |
| RCS / Intensity | σ | dBsm | –5 – 40 |

Each frame holds `max_points = 64` detections (zero-padded if fewer real detections).

---

## Model architecture

```
Input (batch, 64×5=320)
        │
    Encoder MLP
  320 → 256 → 128 → 64
        │
   (μ, log σ²) ∈ R^16
        │
  Reparameterise: z = μ + ε·σ
        │
    Decoder MLP
   16 → 64 → 128 → 256 → 320
        │
Output (batch, 320) → reshape (batch, 64, 5)
```

**Loss function:**

```
L = MSE(x, x̂)  +  β · KL(q(z|x) || N(0,I))
```

`β = 2.0` by default — encourages the latent space to be disentangled and well-structured for interpolation.

---

## Evaluation metrics

| Metric | What it measures |
|--------|-----------------|
| MMD² (RBF kernel, multi-scale σ) | Overall distributional similarity |
| Per-feature KL divergence | Match of individual marginal distributions |
| Physical violation rate | Fraction of points outside sensor bounds |

Typical results after 50 epochs on 5000 frames:

| Metric | Value |
|--------|-------|
| MMD² (σ=1.0) | < 0.01 |
| Avg KL | < 0.15 |
| Physical violation rate | < 2% |

---

## Latent space interpolation

The trained encoder maps two scenes A and B to latent codes `z_A` and `z_B`. Linear interpolation gives a smooth sequence of in-between scenes:

```
z(α) = (1 – α)·z_A  +  α·z_B,   α ∈ [0, 1]
```

This demonstrates that the model has learned a semantically structured scene representation, not just memorised training frames.

---

## Optional: latent diffusion extension

The notebook includes a section that trains a 20-step DDPM score network entirely in latent space. This replaces the simple Gaussian prior sampling (`z ~ N(0,I)`) with a learned denoising process, improving sample quality at the cost of ~30 extra training epochs.

---

## Requirements

```
torch>=2.0
numpy>=1.24
matplotlib>=3.7
scipy>=1.10
scikit-learn>=1.2
jupyter
```

---

## Reproducing results

```bash
python train.py --seed 42 --n_frames 5000 --epochs 50 --beta 2.0 --latent_dim 16
python evaluation/evaluate.py --run_dir runs/<your_run_id>
```

---

## Possible extensions

- Replace the MLP encoder with a PointNet-style permutation-invariant architecture
- Condition the VAE on scene type (highway / urban / parking) for class-conditional generation
- Scale to real radar datasets (nuScenes radar, Oxford Radar RobotCar)
- Add a Frechet Radar Distance (FRD) metric analogous to FID for images
- Train a flow-matching model in latent space as an alternative to DDPM
