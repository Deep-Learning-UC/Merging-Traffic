"""
SimBa networks in Flax for PPO+ (same architecture as simba.py).

SimbaPolicy / SimbaCritic are ppo_plus.networks.Policy / OriginalCritic with the MLP body
swapped for SimbaMLP. Same fields, same outputs, so the PPO+ update code doesn't change.
"""
import distrax
import flax.linen as nn
import jax.numpy as jnp

from ppo_plus.networks import OriginalCritic, Policy, layer_init
from simba import BLOCKS


class ResidualBlock(nn.Module):
    width: int

    @nn.compact
    def __call__(self, x):
        y = nn.LayerNorm()(x)
        y = nn.Dense(4 * self.width, kernel_init=nn.initializers.he_normal())(y)
        y = nn.Dense(self.width, kernel_init=nn.initializers.he_normal())(nn.relu(y))
        return x + y


class SimbaMLP(nn.Module):
    width: int
    blocks: int = BLOCKS

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.width, kernel_init=nn.initializers.orthogonal())(x)
        for _ in range(self.blocks):
            x = ResidualBlock(self.width)(x)
        return nn.LayerNorm()(x)


class SimbaPolicy(Policy):
    @nn.compact
    def __call__(self, observations, temperature=1.0):
        features = SimbaMLP(self.hidden_dims[0])(observations)
        kernel_init, bias_init = layer_init(self.final_fc_init_scale)
        means = nn.Dense(self.action_dim, kernel_init=kernel_init, bias_init=bias_init, name="means")(features)
        log_stds = nn.Dense(self.action_dim, kernel_init=kernel_init, bias_init=bias_init, name="log_stds")(features)
        log_stds = jnp.clip(log_stds, -10, 2)
        distribution = distrax.MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds) * temperature)
        if self.tanh_squash_distribution:
            distribution = distrax.Transformed(distribution, distrax.Block(distrax.Tanh(), ndims=1))
        return distribution


class SimbaCritic(OriginalCritic):
    @nn.compact
    def __call__(self, observations, actions):
        features = SimbaMLP(self.hidden_dims[0])(jnp.concatenate([observations, actions], -1))
        kernel_init, bias_init = layer_init()
        q = nn.Dense(1, kernel_init=kernel_init, bias_init=bias_init)(features)
        return jnp.squeeze(q, -1)
