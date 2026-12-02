"""
Reversal Q-Learning (RQL) Core Networks and Flow ODE Integrator.
Based on Oberai, Park, and Levine (UC Berkeley, arXiv:2606.17551).
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal embedding for flow time t in [0, 1]."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class FlowVelocityActor(nn.Module):
    """Velocity field v_theta(x_t, t, s) predicting dx/dt."""
    def __init__(self, state_dim, action_dim, hidden_dim=256, time_emb_dim=64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.Mish(),
        )
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim + time_emb_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, s, x_t, t):
        t_emb = self.time_mlp(t)
        inp = torch.cat([s, x_t, t_emb], dim=-1)
        return self.net(inp)


class ExpandedMDPCritic(nn.Module):
    """Critic Q_phi(s, x_t, t) evaluated at intermediate flow refinement steps."""
    def __init__(self, state_dim, action_dim, hidden_dim=256, time_emb_dim=64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.Mish(),
        )
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim + time_emb_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, s, x_t, t):
        t_emb = self.time_mlp(t)
        inp = torch.cat([s, x_t, t_emb], dim=-1)
        return self.net(inp)


class TwinCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.q1 = ExpandedMDPCritic(state_dim, action_dim, hidden_dim)
        self.q2 = ExpandedMDPCritic(state_dim, action_dim, hidden_dim)

    def forward(self, s, x_t, t):
        return self.q1(s, x_t, t), self.q2(s, x_t, t)


class FlowODE:
    """Euler integration for forward generation and flow reversal."""
    def __init__(self, actor, num_steps=10):
        self.actor = actor
        self.num_steps = num_steps

    @torch.no_grad()
    def sample_action(self, s, deterministic=False):
        return self.generate(s, deterministic)

    def generate(self, s, deterministic=False):
        # same as sample_action but keeps gradients, the actor's Q-guidance loss needs them
        B = s.shape[0]
        device = s.device
        action_dim = self.actor.net[-1].out_features

        x_t = torch.zeros(B, action_dim, device=device) if deterministic else torch.randn(B, action_dim, device=device)
        dt = 1.0 / self.num_steps

        for i in range(self.num_steps):
            t_val = i * dt
            t = torch.full((B,), t_val, device=device)
            v = self.actor(s, x_t, t)
            x_t = x_t + v * dt

        return x_t

    @torch.no_grad()
    def reverse_flow(self, s, action, target_t):
        # each sample goes back to its own target_t, before every sample stopped at target_t.min()
        # x_t lands on the grid time floor(t / dt) * dt, which gets returned too so the critic sees the real time
        B = s.shape[0]
        device = s.device
        x_t = action.clone()
        dt = 1.0 / self.num_steps

        for i in reversed(range(self.num_steps)):
            active = ((i + 1) * dt > target_t).float()[:, None]  # still above its target time
            if not active.any():
                break
            tau_val = (i + 1) * dt
            tau = torch.full((B,), tau_val, device=device)
            v = self.actor(s, x_t, tau)
            x_t = x_t - active * v * dt

        landed_t = torch.floor(target_t / dt + 1e-6).clamp(0, self.num_steps) * dt
        return x_t, landed_t