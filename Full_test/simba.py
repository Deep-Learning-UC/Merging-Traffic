"""
SimBa (Lee et al., "SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL", ICLR 2025).

Shared pieces for every *_simba.py file in this folder. SimBa only changes the network,
so the copied models (ppo_plus/, rql_*.py, q_lambda_agent.py) are not edited. Each
*_simba.py file subclasses the original and swaps in these parts:

  1. observation normalization  running mean / variance of every obs feature (RSNorm)
  2. residual blocks             embed -> N x [x + MLP(LayerNorm(x))] -> LayerNorm
                                 MLP = Linear(w, 4w) -> ReLU -> Linear(4w, w)

Run scripts from inside Full_test so the copies here are the ones that get imported.
"""
import contextlib
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize
from torch import nn

# profile_test has the environment, variables.py and train.py that the copied wrappers import.
# appended (not inserted) so the copies in Full_test win over the ones in profile_test
ROOT = Path(__file__).resolve().parents[1]
for folder in (Path(__file__).resolve().parent, ROOT, ROOT / "profile_test"):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

BLOCKS = 2     # residual blocks per network. the baselines have 2 hidden layers
CLIP = 10.0    # the paper doesn't clip, but rare features blow up to ~10,000 without it
EPS = 1e-8


# ------------------------------------------------------------------ network (torch)
class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)
        for layer in (self.fc1, self.fc2):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(self.norm(x))))


class SimbaEncoder(nn.Module):
    """embed -> residual blocks -> LayerNorm. Output size = width."""

    def __init__(self, in_dim, width=256, blocks=BLOCKS):
        super().__init__()
        self.embed = nn.Linear(in_dim, width)
        nn.init.orthogonal_(self.embed.weight)
        nn.init.zeros_(self.embed.bias)
        self.blocks = nn.Sequential(*[ResidualBlock(width) for _ in range(blocks)])
        self.post_norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.post_norm(self.blocks(self.embed(x)))


# ------------------------------------------------------------------ observation normalization
def normalize_vec_env(env):
    """Training env with running obs normalization (no reward scaling)."""
    if not isinstance(env, VecEnv):
        env = DummyVecEnv([lambda: env])
    return VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=CLIP, epsilon=EPS)


def normalize(obs, rms):
    """Same math as VecNormalize, for predict() on raw observations."""
    obs = (np.asarray(obs, dtype=np.float32) - rms.mean) / np.sqrt(rms.var + EPS)
    return np.clip(obs, -CLIP, CLIP).astype(np.float32)


def stats_path(model_path):
    """The normalization stats live next to the model: NAME.zip -> NAME_obs_norm.npz"""
    path = Path(model_path)
    return path.with_name(path.name.removesuffix(".zip").removesuffix(".pth") + "_obs_norm.npz")


def save_stats(model_path, rms):
    np.savez(stats_path(model_path), mean=rms.mean, var=rms.var, count=rms.count)


def load_stats(model_path):
    with np.load(stats_path(model_path)) as f:
        rms = RunningMeanStd(shape=f["mean"].shape)
        rms.mean, rms.var, rms.count = f["mean"], f["var"], float(f["count"])
    return rms


@contextlib.contextmanager
def swap(module, **replacements):
    """Temporarily replace names in a module, e.g. the network classes a copied model builds."""
    originals = {name: getattr(module, name) for name in replacements}
    for name, value in replacements.items():
        setattr(module, name, value)
    try:
        yield
    finally:
        for name, value in originals.items():
            setattr(module, name, value)
