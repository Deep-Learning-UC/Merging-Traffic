
"""
Aarohi Shah - Distributional Q(lambda)-C51 Project
Stage 1: C51 baseline
Stage 2: Off-policy Distributional Q(lambda) update

Merging Traffic - Deep Learning Final Project
"""

import sys
import random
from pathlib import Path
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Locate the repository root from docs/research/test_code
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from environment import create_env


# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

SEED = 42
GAMMA = 0.99
LEARNING_RATE = 1e-4
BATCH_SIZE = 64
BUFFER_SIZE = 50000
LEARNING_STARTS = 1000
TARGET_UPDATE = 500
TOTAL_STEPS = 10000

NUM_ATOMS = 51
V_MIN = -20.0
V_MAX = 20.0

# Reserved for Stage 2
LAMBDA = 0.4
ALPHA = 0.6
TRACE_LENGTH = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -------------------------------------------------
# 1. Distributional Q-Network (C51)
# -------------------------------------------------

class C51Network(nn.Module):

    def __init__(self, obs_dim, num_actions):
        super().__init__()

        self.num_actions = num_actions

        self.network = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions * NUM_ATOMS)
        )

        self.register_buffer(
            "support",
            torch.linspace(V_MIN, V_MAX, NUM_ATOMS)
        )

    def forward(self, obs):
        obs = obs.reshape(obs.shape[0], -1)

        logits = self.network(obs)
        logits = logits.reshape(
            -1, self.num_actions, NUM_ATOMS
        )

        return F.softmax(logits, dim=-1)

    def q_values(self, obs):
        probabilities = self.forward(obs)
        return (probabilities * self.support).sum(dim=-1)


# -------------------------------------------------
# 2. Replay Buffer
# -------------------------------------------------

class ReplayBuffer:

    def __init__(self, capacity=BUFFER_SIZE):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward,
            next_state, terminated):

        self.buffer.append((
            np.asarray(state, dtype=np.float32).copy(),
            int(action),
            float(reward),
            np.asarray(
                next_state, dtype=np.float32
            ).copy(),
            float(terminated)
        ))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(
            *batch
        )

        return (
            torch.as_tensor(
                np.stack(states), device=DEVICE
            ),
            torch.as_tensor(
                actions, dtype=torch.long, device=DEVICE
            ),
            torch.as_tensor(
                rewards, dtype=torch.float32, device=DEVICE
            ),
            torch.as_tensor(
                np.stack(next_states), device=DEVICE
            ),
            torch.as_tensor(
                dones, dtype=torch.float32, device=DEVICE
            )
        )

    def __len__(self):
        return len(self.buffer)


# -------------------------------------------------
# 3. C51 Categorical Projection
# -------------------------------------------------

def categorical_projection(next_dist, rewards, dones):

    delta_z = (V_MAX - V_MIN) / (NUM_ATOMS - 1)

    support = torch.linspace(
        V_MIN, V_MAX, NUM_ATOMS, device=DEVICE
    )

    target_z = (
        rewards.unsqueeze(1)
        + GAMMA * (1 - dones.unsqueeze(1)) * support
    )

    target_z = target_z.clamp(V_MIN, V_MAX)

    b = (target_z - V_MIN) / delta_z
    lower = b.floor().long()
    upper = b.ceil().long()

    projected = torch.zeros_like(next_dist)

    projected.scatter_add_(
        1, lower, next_dist * (upper.float() - b)
    )

    projected.scatter_add_(
        1, upper, next_dist * (b - lower.float())
    )

    # Handle atoms that land exactly on a support point
    equal = (lower == upper)
    projected.scatter_add_(
        1, lower, next_dist * equal.float()
    )

    return projected


# -------------------------------------------------
# 4. C51 Agent
# -------------------------------------------------

class QLambdaAgent:

    def __init__(self, obs_dim, num_actions):

        self.num_actions = num_actions

        self.online = C51Network(
            obs_dim, num_actions
        ).to(DEVICE)

        self.target = C51Network(
            obs_dim, num_actions
        ).to(DEVICE)

        self.target.load_state_dict(
            self.online.state_dict()
        )

        self.optimizer = torch.optim.Adam(
            self.online.parameters(),
            lr=LEARNING_RATE
        )

        self.memory = ReplayBuffer()
        self.steps = 0

    def act(self, obs, epsilon=0.0):

        if random.random() < epsilon:
            return random.randrange(self.num_actions)

        state = torch.as_tensor(
            np.asarray(obs, dtype=np.float32),
            device=DEVICE
        ).reshape(1, -1)

        with torch.no_grad():
            values = self.online.q_values(state)

        return int(values.argmax(dim=1).item())

    def remember(self, state, action, reward,
                 next_state, terminated):

        self.memory.add(
            state, action, reward, next_state, terminated
        )

    def update(self):

        if len(self.memory) < LEARNING_STARTS:
            return None

        states, actions, rewards, next_states, dones = (
            self.memory.sample(BATCH_SIZE)
        )

        with torch.no_grad():

            # Double-DQN-style action selection
            next_actions = self.online.q_values(
                next_states
            ).argmax(dim=1)

            next_distributions = self.target(
                next_states
            )

            selected_next = next_distributions[
                torch.arange(BATCH_SIZE, device=DEVICE),
                next_actions
            ]

            targets = categorical_projection(
                selected_next, rewards, dones
            )

        predictions = self.online(states)[
            torch.arange(BATCH_SIZE, device=DEVICE),
            actions
        ]

        loss = -(
            targets * torch.log(predictions.clamp(min=1e-8))
        ).sum(dim=1).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.online.parameters(), max_norm=10.0
        )
        self.optimizer.step()

        self.steps += 1

        if self.steps % TARGET_UPDATE == 0:
            self.target.load_state_dict(
                self.online.state_dict()
            )

        return float(loss.item())

    def save(self, path):
        torch.save(self.online.state_dict(), path)

    def load(self, path):
        self.online.load_state_dict(
            torch.load(
                path, map_location=DEVICE, weights_only=True
            )
        )
        self.target.load_state_dict(
            self.online.state_dict()
        )


# -------------------------------------------------
# 5. Training
# -------------------------------------------------

def train():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    env = create_env(
        scenario="training",
        render_mode=None,
        flatten_observation=True,
        seed=SEED
    )

    assert isinstance(
        env.action_space, gym.spaces.Discrete
    ), "C51 requires a discrete action space."

    obs_dim = int(np.prod(env.observation_space.shape))
    num_actions = env.action_space.n

    agent = QLambdaAgent(obs_dim, num_actions)

    print("Device:", DEVICE)
    print("Observation dimension:", obs_dim)
    print("Actions:", num_actions)
    print("Training C51 baseline...")

    state, _ = env.reset(seed=SEED)
    episode_reward = 0.0
    episode = 0

    for step in range(1, TOTAL_STEPS + 1):

        epsilon = max(
            0.05,
            1.0 - step / (TOTAL_STEPS * 0.8)
        )

        action = agent.act(state, epsilon)

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        agent.remember(
            state, action, reward, next_state, terminated
        )

        loss = agent.update()

        episode_reward += reward
        state = next_state

        if terminated or truncated:
            episode += 1

            if episode % 10 == 0:
                print(
                    f"Episode {episode} | "
                    f"Step {step} | "
                    f"Reward {episode_reward:.2f} | "
                    f"Loss {loss}"
                )

            state, _ = env.reset()
            episode_reward = 0.0

    output_path = Path(__file__).with_name(
        "c51_baseline.pth"
    )

    agent.save(output_path)
    env.close()

    print("Training complete.")
    print("Model saved to:", output_path)


if __name__ == "__main__":
    train()
