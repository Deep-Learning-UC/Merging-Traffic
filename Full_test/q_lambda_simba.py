"""
QLambdaAgent_SimBa: the Q(lambda)-C51 agent with a SimBa network. Use it exactly like QLambdaAgent.

This agent has no env wrapper, so it normalizes observations itself:
  - remember() updates the running stats with every new observation (training only)
  - the replay buffer stores raw observations and normalizes them with the current stats when
    sampled. normalizing before storing left old transitions on the stats from when they were
    stored, so updates mixed differently scaled states
  - act() normalizes before handing observations to the original agent, so act() still takes
    raw observations
  - save() / load() keep the normalization stats
"""
import numpy as np
from stable_baselines3.common.running_mean_std import RunningMeanStd
from torch import nn

import q_lambda_agent
from q_lambda_agent import ATOMS, BUFFER_CAPACITY, C51Network, QLambdaAgent, TrajectoryReplay
from simba import SimbaEncoder, load_stats, normalize, save_stats, swap


class SimbaC51Network(C51Network):
    def __init__(self, obs_dim, actions):
        super().__init__(obs_dim, actions)
        self.net = nn.Sequential(SimbaEncoder(obs_dim, 256), nn.Linear(256, actions * ATOMS))


class NormalizedReplay(TrajectoryReplay):
    """Stores raw observations, sample() normalizes s and s_next with the agent's current stats."""
    def __init__(self, capacity, agent):
        super().__init__(capacity)
        self.agent = agent

    def sample(self, batch):
        rms = self.agent.obs_rms
        return [[(normalize(s, rms), a, r, normalize(s_next, rms), terminated, truncated, epsilon)
                 for s, a, r, s_next, terminated, truncated, epsilon in fragment]
                for fragment in super().sample(batch)]


class QLambdaAgent_SimBa(QLambdaAgent):
    def __init__(self, obs_dim, num_actions):
        with swap(q_lambda_agent, C51Network=SimbaC51Network):
            super().__init__(obs_dim, num_actions)
        self.obs_rms = RunningMeanStd(shape=(obs_dim,))
        self.memory = NormalizedReplay(BUFFER_CAPACITY, self)

    def act(self, state, epsilon=0.0):
        return super().act(normalize(np.ravel(state), self.obs_rms), epsilon)

    def remember(self, s, a, r, s_next, terminated, truncated, epsilon):
        if self.total_observations == 0:
            self.obs_rms.update(np.ravel(s)[None])
        self.obs_rms.update(np.ravel(s_next)[None])
        super().remember(np.ravel(s), a, r, np.ravel(s_next), terminated, truncated, epsilon)

    def save(self, filename):
        super().save(filename)
        save_stats(filename, self.obs_rms)

    def load(self, filename):
        super().load(filename)
        self.obs_rms = load_stats(filename)
