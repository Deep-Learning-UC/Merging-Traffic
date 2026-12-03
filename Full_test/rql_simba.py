"""
RQL_SimBa: the RQL wrapper with SimBa networks. Use it exactly like RQL.

  - the flow actor and both critics get SimBa bodies (the time embedding is unchanged)
  - the training env gets running obs normalization
  - the replay buffer stores raw observations and normalizes them with the current stats when
    sampled. storing the env's normalized observations left old transitions on the stats from
    when they were stored, so updates mixed differently scaled states (same fix as q_lambda_simba)
  - the actor's Q-guidance weight is 1.0 instead of 0.1. the bigger SimBa actor fits the replay
    buffer so closely that 0.1 couldn't pull it toward better actions, so it kept copying its own
    early random driving and never learned (about 1% exit vs 48% without SimBa)
  - predict() takes raw observations, save() / load() keep the normalization stats
"""
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize
from torch import nn

import rql_wrapper
from rql_model import ExpandedMDPCritic, FlowVelocityActor, TwinCritic
from rql_wrapper import RQL, ReplayBuffer
from simba import CLIP, EPS, SimbaEncoder, load_stats, normalize, save_stats, swap

Q_GUIDANCE_WEIGHT = 1.0  # rql_wrapper's default is 0.1


class SimbaFlowActor(FlowVelocityActor):
    def __init__(self, state_dim, action_dim, hidden_dim=256, time_emb_dim=64):
        super().__init__(state_dim, action_dim, hidden_dim, time_emb_dim)
        # the last layer has to stay a Linear: FlowODE reads net[-1].out_features
        self.net = nn.Sequential(SimbaEncoder(state_dim + action_dim + time_emb_dim, hidden_dim),
                                 nn.Linear(hidden_dim, action_dim))


class SimbaFlowCritic(ExpandedMDPCritic):
    def __init__(self, state_dim, action_dim, hidden_dim=256, time_emb_dim=64):
        super().__init__(state_dim, action_dim, hidden_dim, time_emb_dim)
        self.net = nn.Sequential(SimbaEncoder(state_dim + action_dim + time_emb_dim, hidden_dim),
                                 nn.Linear(hidden_dim, 1))


class SimbaTwinCritic(TwinCritic):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__(state_dim, action_dim, hidden_dim)
        self.q1 = SimbaFlowCritic(state_dim, action_dim, hidden_dim)
        self.q2 = SimbaFlowCritic(state_dim, action_dim, hidden_dim)


class RawObsVecNormalize(VecNormalize):
    """VecNormalize that also keeps the raw obs each action was chosen on (old_obs is the raw obs
    after the latest step / reset, which already has the auto-reset obs after a done, like before)"""
    def step_async(self, actions):
        self.prev_raw = self.old_obs.copy()
        super().step_async(actions)


class RawObsReplayBuffer(ReplayBuffer):
    """RQL.learn() hands add() the normalized obs, this stores the env's raw ones instead.
    learn() calls add() once per env per step, in env order."""
    def __init__(self, env, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.env, self.next_env = env, 0

    def add(self, state, action, reward, next_state, done):
        i, self.next_env = self.next_env, (self.next_env + 1) % self.env.num_envs
        super().add(self.env.prev_raw[i].ravel(), action, reward, self.env.old_obs[i].ravel(), done)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        rms = self.env.obs_rms
        return tuple(torch.tensor(x, device=self.device) for x in (
            normalize(self.states[idx], rms), self.actions[idx], self.rewards[idx],
            normalize(self.next_states[idx], rms), self.dones[idx]))


def simba_networks():
    return swap(rql_wrapper, FlowVelocityActor=SimbaFlowActor, TwinCritic=SimbaTwinCritic)


class RQL_SimBa(RQL):
    def __init__(self, policy, env, *args, **kwargs):
        with simba_networks():
            super().__init__(policy, normalize_env(env), *args, **kwargs)
        self.obs_rms = self.env.obs_rms
        self.replay_buffer = RawObsReplayBuffer(self.env, self.state_dim, self.action_dim,
                                                self.buffer_size, device=self.device)
        self.q_guidance_weight = Q_GUIDANCE_WEIGHT

    def predict(self, observation, state=None, episode_start=None, deterministic=True):
        return super().predict(normalize(observation, self.obs_rms), state, episode_start, deterministic)

    def save(self, path):
        super().save(path)
        save_stats(path, self.obs_rms)

    @classmethod
    def load(cls, path, device="cpu", **kwargs):
        with simba_networks():
            model = super().load(path, device, **kwargs)
        model.obs_rms = load_stats(path)
        return model


def normalize_env(env):
    """simba.normalize_vec_env, but keeping the raw obs for the replay buffer"""
    if not isinstance(env, VecEnv):
        env = DummyVecEnv([lambda: env])
    return RawObsVecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=CLIP, epsilon=EPS)
