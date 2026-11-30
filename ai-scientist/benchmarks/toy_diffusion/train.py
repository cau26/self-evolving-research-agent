"""Toy Diffusion 2D baseline.

A small DDPM denoises a mixture of 8 Gaussians in the plane. The run is
sized for CPU and must finish in under two minutes. It always writes:

- metrics.json
- loss_curve.png
- samples.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _find_project_root() -> Path:
    """Find the repo root even after this file is copied into runs/.

    ``parents[2]`` is correct only for ``benchmarks/toy_diffusion/train.py``.
    A sandbox copy lives under ``runs/.../train.py``.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "benchmarks" / "output_contract.py").is_file():
            return parent
    if len(here.parents) > 2:
        return here.parents[2]
    return here.parent


PROJECT_ROOT = _find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.output_contract import write_run_output

BENCHMARK = "toy_diffusion"
BASELINE_NAME = "mlp_ddpm_8gaussians"
PRIMARY_METRIC = "kl_divergence"
PRIMARY_GOAL = "minimize"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "baseline_out"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_mixture(n: int, seed: int, std: float = 0.2) -> np.ndarray:
    """Eight isotropic Gaussians placed on a circle of radius 2."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    centers = np.stack([2.0 * np.cos(angles), 2.0 * np.sin(angles)], axis=1)
    which = rng.integers(0, 8, size=n)
    noise = rng.normal(0.0, std, size=(n, 2))
    return (centers[which] + noise).astype(np.float32)


class NoiseMLP(nn.Module):
    """Predict the diffusion noise from (x_t, normalized timestep)."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, t_norm], dim=1))


class DiffusionSchedule:
    def __init__(self, timesteps: int, device: torch.device) -> None:
        # Short chains need a larger final beta. The usual 0.02 schedule
        # never reaches pure noise when T is only a few dozen steps.
        betas = torch.linspace(1e-4, 0.2, timesteps, device=device)
        alphas = 1.0 - betas
        self.timesteps = timesteps
        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = torch.cumprod(alphas, dim=0)

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
    ) -> torch.Tensor:
        ab = self.alpha_bar[t].unsqueeze(1)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps


def _t_norm(t: torch.Tensor, timesteps: int) -> torch.Tensor:
    denom = max(timesteps - 1, 1)
    return t.float().unsqueeze(1) / denom


def noise_mse(
    model: NoiseMLP,
    schedule: DiffusionSchedule,
    data: torch.Tensor,
    batch_size: int,
    batches: int,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(batches):
            idx = torch.randint(0, data.shape[0], (batch_size,), device=data.device)
            x0 = data[idx]
            t = torch.randint(0, schedule.timesteps, (batch_size,), device=data.device)
            eps = torch.randn_like(x0)
            pred = model(schedule.q_sample(x0, t, eps), _t_norm(t, schedule.timesteps))
            losses.append(float(F.mse_loss(pred, eps)))
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def sample_model(
    model: NoiseMLP, schedule: DiffusionSchedule, n: int, device: torch.device
) -> torch.Tensor:
    model.eval()
    x = torch.randn(n, 2, device=device)
    for step in reversed(range(schedule.timesteps)):
        t = torch.full((n,), step, device=device, dtype=torch.long)
        eps = model(x, _t_norm(t, schedule.timesteps))
        beta = schedule.betas[step]
        alpha = schedule.alphas[step]
        ab = schedule.alpha_bar[step]
        mean = (1.0 / alpha.sqrt()) * (x - beta / (1.0 - ab).sqrt() * eps)
        if step > 0:
            x = mean + beta.sqrt() * torch.randn_like(x)
        else:
            x = mean
    model.train()
    return x


def histogram_kl(
    real: np.ndarray, fake: np.ndarray, bins: int = 32, span: float = 4.0
) -> float:
    """KL(data || model) on a fixed 2D grid. Lower means closer samples."""
    grid = ((-span, span), (-span, span))
    real_hist, _, _ = np.histogram2d(real[:, 0], real[:, 1], bins=bins, range=grid)
    fake_hist, _, _ = np.histogram2d(fake[:, 0], fake[:, 1], bins=bins, range=grid)
    p = real_hist.astype(np.float64) + 1e-6
    q = fake_hist.astype(np.float64) + 1e-6
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


def save_loss_curve(
    path: Path, steps: list[int], train_loss: list[float], val_steps: list[int], val_loss: list[float]
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(steps, train_loss, color="#1f4e79", linewidth=1.4, label="Train noise MSE")
    ax.plot(val_steps, val_loss, color="#c45911", linewidth=1.8, marker="o", label="Val noise MSE")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Noise MSE")
    ax.set_title("Toy Diffusion 2D — baseline loss")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_samples(path: Path, real: np.ndarray, fake: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True, sharey=True)
    axes[0].scatter(real[:, 0], real[:, 1], s=6, c="#1f4e79", alpha=0.65, linewidths=0)
    axes[1].scatter(fake[:, 0], fake[:, 1], s=6, c="#c45911", alpha=0.65, linewidths=0)
    axes[0].set_title("Target mixture")
    axes[1].set_title("Baseline samples")
    for ax in axes:
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)
    fig.suptitle("Toy Diffusion 2D — data vs generated")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train(output_dir: Path, seed: int) -> Path:
    started = time.perf_counter()
    set_seed(seed)
    device = torch.device("cpu")
    torch.set_num_threads(4)

    timesteps = 50
    train_steps = 1500
    batch_size = 256
    hidden = 128
    lr = 1e-3
    n_train = 4096
    n_val = 1024
    n_samples = 1024

    x_train = torch.from_numpy(sample_mixture(n_train, seed)).to(device)
    x_val = torch.from_numpy(sample_mixture(n_val, seed + 1)).to(device)
    model = NoiseMLP(hidden).to(device)
    schedule = DiffusionSchedule(timesteps, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    step_idx: list[int] = []
    train_curve: list[float] = []
    val_idx: list[int] = []
    val_curve: list[float] = []

    model.train()
    for step in range(1, train_steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        x0 = x_train[idx]
        t = torch.randint(0, timesteps, (batch_size,), device=device)
        eps = torch.randn_like(x0)
        pred = model(schedule.q_sample(x0, t, eps), _t_norm(t, timesteps))
        loss = F.mse_loss(pred, eps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        step_idx.append(step)
        train_curve.append(float(loss.detach()))
        if step == 1 or step % 100 == 0 or step == train_steps:
            val_idx.append(step)
            val_curve.append(noise_mse(model, schedule, x_val, batch_size, batches=4))

    final_train = noise_mse(model, schedule, x_train, batch_size, batches=4)
    final_val = noise_mse(model, schedule, x_val, batch_size, batches=8)
    generated = sample_model(model, schedule, n_samples, device).cpu().numpy()
    reference = sample_mixture(n_samples, seed + 2)
    kl = histogram_kl(reference, generated)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_loss_curve(output_dir / "loss_curve.png", step_idx, train_curve, val_idx, val_curve)
    save_samples(output_dir / "samples.png", reference, generated)
    elapsed = time.perf_counter() - started

    config = {
        "seed": seed,
        "device": "cpu",
        "timesteps": timesteps,
        "final_alpha_bar": float(schedule.alpha_bar[-1]),
        "train_steps": train_steps,
        "batch_size": batch_size,
        "hidden": hidden,
        "lr": lr,
        "n_train": n_train,
        "n_val": n_val,
        "n_samples": n_samples,
        "n_modes": 8,
        "mode_std": 0.2,
    }
    metrics = {
        "train_loss": final_train,
        "val_loss": final_val,
        "kl_divergence": kl,
    }
    return write_run_output(
        output_dir,
        benchmark=BENCHMARK,
        baseline_name=BASELINE_NAME,
        seed=seed,
        primary_metric=PRIMARY_METRIC,
        primary_goal=PRIMARY_GOAL,
        metrics=metrics,
        elapsed_seconds=elapsed,
        config=config,
        artifacts=["loss_curve.png", "samples.png"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Toy Diffusion 2D baseline")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for metrics.json and chart images",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path = train(args.output_dir, args.seed)
    payload_primary = json_primary(path)
    print(f"benchmark={BENCHMARK}")
    print(f"primary_metric={PRIMARY_METRIC}")
    print(f"primary_value={payload_primary:.6f}")
    print(f"metrics_json={path}")
    return 0


def json_primary(path: Path) -> float:
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["primary_value"])


if __name__ == "__main__":
    raise SystemExit(main())
