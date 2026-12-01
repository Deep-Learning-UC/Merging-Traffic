"""
RQL_SimBa: the RQL wrapper with SimBa networks. Use it exactly like RQL.

  - the flow actor and both critics get SimBa bodies (the time embedding is unchanged)
  - the training env gets running obs normalization
  - predict() takes raw observations, save() / load() keep the normalization stats
"""
from torch import nn

import rql_wrapper
from rql_model import ExpandedMDPCritic, FlowVelocityActor, TwinCritic
from rql_wrapper import RQL
from simba import SimbaEncoder, load_stats, normalize, normalize_vec_env, save_stats, swap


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


def simba_networks():
    return swap(rql_wrapper, FlowVelocityActor=SimbaFlowActor, TwinCritic=SimbaTwinCritic)


class RQL_SimBa(RQL):
    def __init__(self, policy, env, *args, **kwargs):
        with simba_networks():
            super().__init__(policy, normalize_vec_env(env), *args, **kwargs)
        self.obs_rms = self.env.obs_rms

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
