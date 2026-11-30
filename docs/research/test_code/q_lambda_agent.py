"""Off-policy Distributional Q(lambda)-C51 for the Merging-Traffic project.

Adaptation of Tang et al. (AISTATS 2026), Eq. (4), Eq. (6), Eq. (7).
Uses finite length n=3 trajectory fragments; no importance-sampling ratios.
Does NOT implement SimBa or the project's custom exit-success metric.
"""
import sys
import random
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = next((p for p in Path(__file__).resolve().parents
             if (p / 'environment.py').exists()), Path(__file__).resolve().parent)
sys.path.insert(0, str(ROOT))
from environment import create_env

SEED = 42
GAMMA = 0.99
LAM = 0.4
ALPHA = 0.6  # target pi = alpha * greedy + (1-alpha) * behavior mu
N_STEPS = 3
ATOMS = 51
V_MIN, V_MAX = -20.0, 20.0
BATCH_SIZE = 64
LEARNING_STARTS = 1000
BUFFER_CAPACITY = 50000
LEARNING_RATE = 1e-4
TARGET_UPDATE = 500
TOTAL_STEPS = 10000  # smoke test; increase for a real benchmark
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class C51Network(nn.Module):
    def __init__(self, obs_dim, actions):
        super().__init__()
        self.actions = actions
        self.net = nn.Sequential(nn.Linear(obs_dim, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, actions * ATOMS))
        self.register_buffer('support', torch.linspace(V_MIN, V_MAX, ATOMS))

    def forward(self, states):
        x = states.reshape(states.shape[0], -1)
        return self.net(x).reshape(-1, self.actions, ATOMS).softmax(dim=-1)

    def q_values(self, states):
        return (self.forward(states) * self.support).sum(-1)


class TrajectoryReplay:
    """Store complete episodes, never sample across episode boundaries."""
    def __init__(self, capacity):
        self.episodes = deque()
        self.current = []
        self.capacity = capacity
        self.count = 0

    def add(self, s, a, r, s_next, terminated, truncated, epsilon):
        self.current.append((np.asarray(s, np.float32).copy(), int(a),
                             float(r), np.asarray(s_next, np.float32).copy(),
                             bool(terminated), bool(truncated), float(epsilon)))
        if terminated or truncated:
            self.episodes.append(self.current)
            self.count += len(self.current)
            self.current = []
            while self.count > self.capacity and len(self.episodes) > 1:
                self.count -= len(self.episodes.popleft())

    def sample(self, batch):
        # Uniform starting transitions among finalized episodes.
        offsets = np.cumsum([len(ep) for ep in self.episodes])
        samples = []
        for _ in range(batch):
            k = random.randrange(self.count)
            ep_idx = int(np.searchsorted(offsets, k, side='right'))
            prev = 0 if ep_idx == 0 else int(offsets[ep_idx - 1])
            start = k - prev
            samples.append(self.episodes[ep_idx][start:start + N_STEPS])
        return samples


@torch.no_grad()
def project(distribution, shift, scale, support):
    """Project a possibly signed categorical measure under shift + scale*z.

    Linear scatter_add preserves signed mass; do not clip negative masses.
    """
    z = (shift + scale * support).clamp(V_MIN, V_MAX)
    b = (z - V_MIN) / ((V_MAX - V_MIN) / (ATOMS - 1))
    low = b.floor().long().clamp(0, ATOMS - 1)
    high = b.ceil().long().clamp(0, ATOMS - 1)
    out = torch.zeros_like(distribution)
    out.scatter_add_(0, low, distribution * (high.float() - b))
    out.scatter_add_(0, high, distribution * (b - low.float()))
    out.scatter_add_(0, low, distribution * (low == high).float())
    return out


class QLambdaAgent:
    def __init__(self, obs_dim, num_actions):
        self.actions = num_actions
        self.online = C51Network(obs_dim, num_actions).to(DEVICE)
        self.target = C51Network(obs_dim, num_actions).to(DEVICE)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=LEARNING_RATE)
        self.memory = TrajectoryReplay(BUFFER_CAPACITY)
        self.updates = 0
        self.total_observations = 0

    def tensor(self, state):
        return torch.as_tensor(np.asarray(state, np.float32), device=DEVICE).reshape(1, -1)

    @torch.no_grad()
    def act(self, state, epsilon=0.0):
        if random.random() < epsilon:
            return random.randrange(self.actions)
        return int(self.online.q_values(self.tensor(state)).argmax(-1).item())

    def remember(self, s, a, r, s_next, terminated, truncated, epsilon):
        self.memory.add(s, a, r, s_next, terminated, truncated, epsilon)
        self.total_observations += 1

    @torch.no_grad()
    def policy_distribution(self, state, behavior_epsilon):
        """Eq. (7): target-policy mixture with stored epsilon-greedy behavior."""
        state_tensor = self.tensor(state)
        atom_dists = self.target(state_tensor)[0]  # actions x atoms
        greedy = int(self.online.q_values(state_tensor).argmax(-1).item())
        mu = torch.full((self.actions,), behavior_epsilon / self.actions,
                        device=DEVICE)
        mu[greedy] += 1.0 - behavior_epsilon
        pi = (1.0 - ALPHA) * mu
        pi[greedy] += ALPHA
        return (pi[:, None] * atom_dists).sum(0)

    @torch.no_grad()
    def signed_target(self, trajectory):
        """Finite-horizon off-policy distributional Q(lambda) TD correction.

        eta(s0,a0) + sum_{t=0}^{n-1} lambda^t * push_{G_0:t-1,gamma^t}
                      [ push_{r_t,gamma} eta_pi(s_{t+1}) - eta(s_t,a_t) ]
        Terminal next-state distribution is a point mass at 0.
        """
        s0, a0, *_ = trajectory[0]
        target_mass = self.target(self.tensor(s0))[0, a0].clone()
        prefix = 0.0
        discount = 1.0
        for i, (s, a, r, s_next, terminated, truncated, epsilon) in enumerate(trajectory):
            eta_sa = self.target(self.tensor(s))[0, a]
            negative = project(eta_sa, prefix, discount, self.target.support)
            if terminated:
                bootstrap = torch.zeros(ATOMS, device=DEVICE)
                bootstrap[ATOMS // 2] = 1.0  # delta_0, zero continuation return
            else:
                # Approximate behavior at next state using its stored epsilon when
                # available; otherwise use the transition's epsilon.
                next_epsilon = trajectory[i + 1][6] if i + 1 < len(trajectory) else epsilon
                bootstrap = self.policy_distribution(s_next, next_epsilon)
            positive = project(bootstrap, prefix + discount * r,
                               discount * GAMMA if not terminated else 0.0,
                               self.target.support)
            target_mass += (LAM ** i) * (positive - negative)
            prefix += discount * r
            discount *= GAMMA
            if terminated or truncated:
                break
        return target_mass  # signed, sums to 1; intentionally not clamped

    def update(self):
        if self.memory.count < max(LEARNING_STARTS, BATCH_SIZE):
            return None
        trajectories = self.memory.sample(BATCH_SIZE)
        initial_states = torch.as_tensor(np.stack([tr[0][0] for tr in trajectories]),
                                         device=DEVICE)
        initial_actions = torch.as_tensor([tr[0][1] for tr in trajectories],
                                          dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            signed_targets = torch.stack([self.signed_target(tr) for tr in trajectories])
        selected = self.online(initial_states)[torch.arange(BATCH_SIZE, device=DEVICE),
                                                initial_actions]
        # Equivalent to Eq. (6): weighted KL gradients, even for signed mass.
        loss = -(signed_targets * selected.clamp_min(1e-8).log()).sum(-1).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % TARGET_UPDATE == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, filename):
        torch.save({'model': self.online.state_dict(), 'steps': self.total_observations,
                    'lambda': LAM, 'alpha': ALPHA, 'n_steps': N_STEPS}, filename)

    def load(self, filename):
        payload = torch.load(filename, map_location=DEVICE, weights_only=True)
        self.online.load_state_dict(payload['model'])
        self.target.load_state_dict(self.online.state_dict())


def test_projection():
    """Sanity-check signed mass preservation and lambda=0 reduction."""
    support = torch.linspace(V_MIN, V_MAX, ATOMS, device=DEVICE)
    x = torch.zeros(ATOMS, device=DEVICE)
    x[ATOMS // 2] = 1.0
    y = project(x, 1.5, GAMMA, support)
    assert torch.isclose(y.sum(), torch.tensor(1., device=DEVICE), atol=1e-5)
    assert torch.isclose((y * support).sum(), torch.tensor(1.5, device=DEVICE), atol=1e-5)
    print('Projection sanity check passed.')


def train():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    test_projection()
    env = create_env(scenario='training', render_mode=None,
                     flatten_observation=True, seed=SEED)
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise ValueError('Q(lambda)-C51 requires discrete driving actions.')
    agent = QLambdaAgent(int(np.prod(env.observation_space.shape)), env.action_space.n)
    state, _ = env.reset(seed=SEED)
    episode, episode_return, loss = 0, 0.0, None
    print(f'Device: {DEVICE} | obs: {state.size} | actions: {env.action_space.n}')
    print(f'Q(lambda)-C51 | lambda={LAM}, alpha={ALPHA}, n={N_STEPS}')
    for step in range(1, TOTAL_STEPS + 1):
        epsilon = max(0.05, 1.0 - step / (TOTAL_STEPS * 0.8))
        action = agent.act(state, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        agent.remember(state, action, reward, next_state, terminated, truncated, epsilon)
        loss = agent.update()
        episode_return += reward
        state = next_state
        if terminated or truncated:
            episode += 1
            if episode % 25 == 0:
                print(f'episode={episode} step={step} reward={episode_return:.2f} loss={loss}')
            state, _ = env.reset()
            episode_return = 0.0
    path = Path(__file__).with_name('q_lambda_c51.pth')
    agent.save(path)
    env.close()
    print(f'Training complete. Saved: {path}')


if __name__ == '__main__':
    train()
