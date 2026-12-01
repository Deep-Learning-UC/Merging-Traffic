"""
PPO_SimBa: Stable-Baselines3 PPO with SimBa networks. Use it exactly like PPO.

  - separate SimBa encoders for the actor and the critic replace SB3's two MLPs
  - the training env gets running obs normalization
  - predict() takes raw observations, save() / load() keep the normalization stats
"""
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from simba import SimbaEncoder, load_stats, normalize, normalize_vec_env, save_stats


class SimbaExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, width=256):
        super().__init__(observation_space, features_dim=width)
        self.encoder = SimbaEncoder(observation_space.shape[0], width)

    def forward(self, obs):
        return self.encoder(obs.flatten(start_dim=1))


class PPO_SimBa(PPO):
    def __init__(self, policy, env, policy_kwargs=None, **kwargs):
        policy_kwargs = {**(policy_kwargs or {}), "features_extractor_class": SimbaExtractor,
                         "share_features_extractor": False, "net_arch": []}
        # PPO.load() calls this with env=None, then load() fills in obs_rms
        env = normalize_vec_env(env) if env is not None else None
        super().__init__(policy, env, policy_kwargs=policy_kwargs, **kwargs)
        self.obs_rms = env.obs_rms if env is not None else None

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        return super().predict(normalize(observation, self.obs_rms), state, episode_start, deterministic)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["obs_rms"]  # saved in its own file instead

    def save(self, path, *args, **kwargs):
        super().save(path, *args, **kwargs)
        save_stats(path, self.obs_rms)

    @classmethod
    def load(cls, path, *args, **kwargs):
        model = super().load(path, *args, **kwargs)
        model.obs_rms = load_stats(path)
        return model
