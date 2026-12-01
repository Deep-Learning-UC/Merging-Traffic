"""
PPOPlus_SimBa: the PPOPlus wrapper with SimBa networks. Use it exactly like PPOPlus.

  - while PPO+ builds its networks, Policy / OriginalCritic are swapped for the SimBa versions
  - the training env gets running obs normalization
  - predict() takes raw observations, save() / load() keep the normalization stats
"""
from simba import load_stats, normalize, normalize_vec_env, save_stats, swap  # first: sets up imports

import ppo_plus.agent as ppo_plus_agent
from ppo_plus_wrapper import PPOPlus
from simba_flax import SimbaCritic, SimbaPolicy


def simba_networks():
    return swap(ppo_plus_agent, Policy=SimbaPolicy, OriginalCritic=SimbaCritic)


class PPOPlus_SimBa(PPOPlus):
    def __init__(self, policy, env, *args, **kwargs):
        super().__init__(policy, normalize_vec_env(env), *args, **kwargs)
        self.obs_rms = self.env.obs_rms

    def learn(self, total_timesteps, callback=None):
        with simba_networks():
            return super().learn(total_timesteps, callback)

    def predict(self, observation, state=None, episode_start=None, deterministic=True):
        return super().predict(normalize(observation, self.obs_rms), state, episode_start, deterministic)

    def save(self, path):
        super().save(path)
        save_stats(path, self.obs_rms)

    @classmethod
    def load(cls, path, device=None, **kwargs):
        with simba_networks():
            model = super().load(path, device, **kwargs)
        model.obs_rms = load_stats(path)
        return model
