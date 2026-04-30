"""
vae.py
------
β-Variational Autoencoder for radar point cloud generation.

Architecture
------------
Input  : (batch, max_points * 5)  — flattened point cloud
Encoder: MLP → (μ, log σ²) in R^latent_dim
Decoder: MLP → (batch, max_points * 5)

The β hyperparameter (β > 1) encourages a more disentangled latent space
at the cost of slightly worse reconstruction. For sensor data generation
we use β = 2–4.

Loss
----
L = E[||x - x̂||²]  +  β · KL(q(z|x) || p(z))

KL term (analytical):
  KL = -0.5 · Σ(1 + log σ² - μ² - σ²)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


# ─────────────────────────────────────────────
#  Building blocks
# ─────────────────────────────────────────────

def mlp_block(in_dim: int, out_dim: int, dropout: float = 0.1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.LayerNorm(out_dim),
        nn.GELU(),
        nn.Dropout(dropout),
    )


# ─────────────────────────────────────────────
#  Encoder
# ─────────────────────────────────────────────

class Encoder(nn.Module):
    """
    Maps a flattened radar frame → (μ, log_var) in latent space.

    Architecture:
      input_dim → hidden_dims[0] → ... → hidden_dims[-1] → [μ, log_var]
    """

    def __init__(
        self,
        input_dim:   int,
        hidden_dims: Tuple[int, ...] = (256, 128, 64),
        latent_dim:  int = 16,
        dropout:     float = 0.1,
    ):
        super().__init__()
        dims = [input_dim] + list(hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(mlp_block(dims[i], dims[i + 1], dropout))
        self.net = nn.Sequential(*layers)

        self.fc_mu      = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_log_var = nn.Linear(hidden_dims[-1], latent_dim)

        # Initialise output heads with small weights for stable start
        nn.init.xavier_uniform_(self.fc_mu.weight,      gain=0.1)
        nn.init.xavier_uniform_(self.fc_log_var.weight, gain=0.1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h       = self.net(x)
        mu      = self.fc_mu(h)
        log_var = self.fc_log_var(h).clamp(-10, 4)   # clamp for numerical stability
        return mu, log_var


# ─────────────────────────────────────────────
#  Decoder
# ─────────────────────────────────────────────

class Decoder(nn.Module):
    """
    Maps a latent vector z → reconstructed (flattened) radar frame.
    """

    def __init__(
        self,
        latent_dim:  int,
        hidden_dims: Tuple[int, ...] = (64, 128, 256),
        output_dim:  int = 320,   # max_points(64) × features(5)
        dropout:     float = 0.1,
    ):
        super().__init__()
        dims = [latent_dim] + list(hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(mlp_block(dims[i], dims[i + 1], dropout))
        self.net    = nn.Sequential(*layers)
        self.fc_out = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.net(z)
        return self.fc_out(h)


# ─────────────────────────────────────────────
#  β-VAE
# ─────────────────────────────────────────────

class BetaVAE(nn.Module):
    """
    β-VAE for radar point cloud generation.

    Args:
        input_dim   : max_points × feature_dim  (e.g. 64×5 = 320)
        latent_dim  : dimension of latent code   (default 16)
        hidden_dims : MLP layer widths for encoder and decoder
        beta        : KL weight (1 = standard VAE, >1 = more disentangled)
        dropout     : dropout probability in MLP blocks

    Forward:
        x_hat, mu, log_var = model(x)

    Loss:
        use BetaVAE.loss(x, x_hat, mu, log_var)
    """

    def __init__(
        self,
        input_dim:   int   = 320,
        latent_dim:  int   = 16,
        hidden_dims: Tuple[int, ...] = (256, 128, 64),
        beta:        float = 2.0,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.input_dim  = input_dim
        self.latent_dim = latent_dim
        self.beta       = beta

        self.encoder = Encoder(input_dim, hidden_dims,            latent_dim, dropout)
        self.decoder = Decoder(latent_dim, hidden_dims[::-1],     input_dim,  dropout)

    # ── reparameterisation trick ──────────────────────────────────────
    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        z = μ + ε·σ   where ε ~ N(0, I)
        Enables backprop through the sampling step.
        At eval time, just returns μ (no noise).
        """
        if not torch.is_grad_enabled():
            return mu                             # deterministic at inference
        std = (0.5 * log_var).exp()
        eps = torch.randn_like(std)
        return mu + eps * std

    # ── forward pass ─────────────────────────────────────────────────
    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x : (batch, input_dim)  — flattened radar frame

        Returns:
            x_hat   : (batch, input_dim)  — reconstruction
            mu      : (batch, latent_dim)
            log_var : (batch, latent_dim)
        """
        flat  = x.view(x.size(0), -1)
        mu, log_var = self.encoder(flat)
        z     = self.reparameterize(mu, log_var)
        x_hat = self.decoder(z)
        return x_hat, mu, log_var

    # ── loss ──────────────────────────────────────────────────────────
    def loss(
        self,
        x:       torch.Tensor,
        x_hat:   torch.Tensor,
        mu:      torch.Tensor,
        log_var: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute ELBO loss.

        Returns:
            total_loss, recon_loss, kl_loss
        """
        # Reconstruction: MSE over all features
        recon = F.mse_loss(x_hat, x.view(x.size(0), -1), reduction="mean")

        # KL divergence: closed-form for diagonal Gaussian
        # KL = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
        kl = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp()).sum(dim=1).mean()

        total = recon + self.beta * kl
        return total, recon, kl

    # ── convenience methods ───────────────────────────────────────────
    @torch.no_grad()
    def sample(self, n: int, device: str = "cpu") -> torch.Tensor:
        """
        Sample n frames from the prior p(z) = N(0, I).
        Returns: (n, input_dim)
        """
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decoder(z)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode to latent mean (no sampling)."""
        mu, _ = self.encoder(x.view(x.size(0), -1))
        return mu

    @torch.no_grad()
    def interpolate(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        steps: int = 10,
    ) -> torch.Tensor:
        """
        Linear interpolation between two frames in latent space.
        Args:
            x_a, x_b : (1, input_dim)
            steps     : number of interpolation steps (including endpoints)
        Returns:
            (steps, input_dim) decoded frames
        """
        z_a = self.encode(x_a)
        z_b = self.encode(x_b)
        alphas = torch.linspace(0, 1, steps, device=x_a.device)
        z_interp = torch.stack([
            (1 - a) * z_a + a * z_b for a in alphas
        ], dim=0).squeeze(1)
        return self.decoder(z_interp)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = BetaVAE(input_dim=320, latent_dim=16, beta=2.0)
    print(f"Parameters: {model.count_parameters():,}")
    x = torch.randn(8, 64, 5)
    x_hat, mu, log_var = model(x)
    total, recon, kl = model.loss(x, x_hat, mu, log_var)
    print(f"total={total:.4f}  recon={recon:.4f}  kl={kl:.4f}")
    print(f"x_hat shape : {x_hat.shape}")
    samples = model.sample(4)
    print(f"samples     : {samples.shape}")
