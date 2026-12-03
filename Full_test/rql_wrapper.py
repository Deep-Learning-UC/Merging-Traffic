"""
Stable-Baselines3 compatible wrapper around Reversal Q-Learning (RQL).
Supports both discrete meta-actions and continuous control.
"""

import io
import pickle
import zipfile
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from rql_model import FlowODE, FlowVelocityActor, TwinCritic

MAX_GRAD_NORM = 10.0  # same as q_lambda_agent.py. guards against the updates blowing up to NaN
# generated actions are clamped to this box wherever the critic scores them (Q-target and Q-guidance).
# nothing else bounds the flow output, so q_loss pushed it toward ever larger vectors the critic
# overrates: the velocity grew ~100x per integration step (actions ~1e21, then NaN). one-hot
# actions (0 / 1) sit inside the box, and outside it the gradient is 0
ACTION_CLAMP = 1.0


class ReplayBuffer:
    def __init__(self, state_dim, action_dim, capacity=100_000, device="cpu"):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.states[idx], device=self.device),
            torch.tensor(self.actions[idx], device=self.device),
            torch.tensor(self.rewards[idx], device=self.device),
            torch.tensor(self.next_states[idx], device=self.device),
            torch.tensor(self.dones[idx], device=self.device),
        )


class RQL:
    def __init__(self, policy, env, gamma=0.99, seed=0, policy_kwargs=None, verbose=0, **settings):
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.env = env
        self.gamma = gamma
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{self.__class__.__name__}] Initialized on device: {self.device}")

        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.state_dim = int(np.prod(self.observation_space.shape))

        # Check if environment is discrete or continuous
        self.is_discrete = hasattr(self.action_space, "n")
        self.action_dim = self.action_space.n if self.is_discrete else int(np.prod(self.action_space.shape))

        # Hyperparameters
        self.actor_lr = settings.get("actor_lr", 3e-4)
        self.critic_lr = settings.get("critic_lr", 3e-4)
        self.batch_size = settings.get("batch_size", 256)
        self.flow_steps = settings.get("flow_steps", 10)
        self.buffer_size = settings.get("buffer_size", 100_000)
        self.learning_starts = settings.get("learning_starts", 1_000)
        self.tau = settings.get("tau", 0.005)
        self.hidden_dims = settings.get("hidden_dims", 256)
        self.q_guidance_weight = settings.get("q_guidance_weight", 0.1)  # weight of q_loss in the actor loss

        # Networks
        self.actor = FlowVelocityActor(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.critic = TwinCritic(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.target_critic = TwinCritic(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_optim = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=self.critic_lr)

        self.ode = FlowODE(self.actor, num_steps=self.flow_steps)
        self.replay_buffer = ReplayBuffer(self.state_dim, self.action_dim, self.buffer_size, device=self.device)

        self.num_timesteps = 0
        self.ep_info_buffer = deque(maxlen=100)
        self.policy = None

    def get_env(self):
        return self.env

    # ------------------------------------------------------------------ training
    def _train_step(self):
        if self.replay_buffer.size < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # 1. Critic Update via Flow Reversal
        with torch.no_grad():
            next_actions = self.ode.sample_action(next_states, deterministic=False).clamp(-ACTION_CLAMP, ACTION_CLAMP)
            t_one = torch.ones(self.batch_size, device=self.device)
            target_q1, target_q2 = self.target_critic(next_states, next_actions, t_one)
            target_q = torch.min(target_q1, target_q2)
            y = rewards + (1.0 - dones) * self.gamma * target_q

        t = torch.rand(self.batch_size, device=self.device)
        x_t, t = self.ode.reverse_flow(states, actions, t)  # t snapped to where x_t actually is

        current_q1, current_q2 = self.critic(states, x_t, t)
        critic_loss = F.mse_loss(current_q1, y) + F.mse_loss(current_q2, y)

        self.critic_optim.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD_NORM)
        self.critic_optim.step()

        # 2. Flow Matching Actor Update + Q-Guidance
        x_0 = torch.randn_like(actions)
        target_velocity = actions - x_0
        t_actor = torch.rand(self.batch_size, device=self.device)
        x_t_linear = (1.0 - t_actor[:, None]) * x_0 + t_actor[:, None] * actions

        predicted_velocity = self.actor(states, x_t_linear, t_actor)
        flow_loss = F.mse_loss(predicted_velocity, target_velocity)

        # generate() keeps gradients so q_loss actually pushes the actor toward higher Q actions
        # (sample_action() is no_grad, which made q_loss do nothing before)
        sampled_actions = self.ode.generate(states, deterministic=False).clamp(-ACTION_CLAMP, ACTION_CLAMP)
        t_ones = torch.ones(self.batch_size, device=self.device)
        q1_actor, q2_actor = self.critic(states, sampled_actions, t_ones)
        q_loss = -torch.min(q1_actor, q2_actor).mean()

        total_actor_loss = flow_loss + self.q_guidance_weight * q_loss

        self.actor_optim.zero_grad()
        total_actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), MAX_GRAD_NORM)
        self.actor_optim.step()
        self.critic_optim.zero_grad()  # q_loss also left gradients on the critic, clear them

        # Target critic soft-update
        for param, target_param in zip(self.critic.parameters(), self.target_critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def learn(self, total_timesteps, callback=None):
        if callback is not None:
            callback.init_callback(self)
            callback.on_training_start(locals(), globals())

        is_vec_env = hasattr(self.env, "num_envs")
        num_envs = getattr(self.env, "num_envs", 1)

        reset_res = self.env.reset()
        obs = reset_res[0] if (not is_vec_env and isinstance(reset_res, tuple)) else reset_res
        if not is_vec_env:
            obs = np.expand_dims(obs, 0)

        ep_rewards = np.zeros(num_envs, dtype=np.float32)

        while self.num_timesteps < total_timesteps:
            # Action selection
            if self.replay_buffer.size < self.learning_starts:
                if self.is_discrete:
                    raw_discrete = np.array([self.action_space.sample() for _ in range(num_envs)])
                    # Convert discrete int to one-hot float representation for flow buffer
                    act_vectors = np.zeros((num_envs, self.action_dim), dtype=np.float32)
                    act_vectors[np.arange(num_envs), raw_discrete] = 1.0
                    env_actions = raw_discrete
                else:
                    act_vectors = np.array([self.action_space.sample() for _ in range(num_envs)], dtype=np.float32)
                    env_actions = act_vectors
            else:
                s_tensor = torch.tensor(obs.reshape(num_envs, -1), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    act_vectors = self.ode.sample_action(s_tensor, deterministic=False).cpu().numpy()
                if self.is_discrete:
                    env_actions = np.argmax(act_vectors, axis=-1)
                    # store the one-hot of the action the env actually ran (like the warm-up above does).
                    # storing the raw flow output let q_loss push the vectors up and the flow loss then
                    # imitated them, so they grew without bound: argmax froze on one action, or NaN
                    act_vectors = np.eye(self.action_dim, dtype=np.float32)[env_actions]
                else:
                    env_actions = act_vectors

            # Step environment
            step_action = env_actions if is_vec_env else (int(env_actions[0]) if self.is_discrete else env_actions[0])
            step_result = self.env.step(step_action)

            if is_vec_env:
                next_obs, rewards, dones, infos = step_result
            else:
                ns_single, r_single, term, trunc, info_single = step_result
                next_obs = np.expand_dims(ns_single, 0)
                rewards = np.array([r_single], dtype=np.float32)
                dones = np.array([term or trunc], dtype=bool)
                infos = [info_single]

            self.num_timesteps += num_envs

            # Store continuous action representations in buffer
            for i in range(num_envs):
                s_i = obs[i].flatten()
                ns_i = next_obs[i].flatten()
                self.replay_buffer.add(s_i, act_vectors[i], rewards[i], ns_i, dones[i])
                ep_rewards[i] += rewards[i]

                if dones[i]:
                    outcome = infos[i].get("outcome") if isinstance(infos, (list, tuple)) else None
                    self.ep_info_buffer.append({"r": float(ep_rewards[i]), "outcome": outcome})
                    ep_rewards[i] = 0.0
                    if not is_vec_env:
                        rst = self.env.reset()
                        next_obs = np.expand_dims(rst[0] if isinstance(rst, tuple) else rst, 0)

            obs = next_obs

            # Gradient update steps
            if self.replay_buffer.size >= self.learning_starts:
                for _ in range(num_envs):
                    self._train_step()

            if callback is not None:
                callback.update_locals({"dones": dones})
                if not callback.on_step():
                    break

        if callback is not None:
            callback.on_training_end()

        return self

    # ------------------------------------------------------------------ inference
    def predict(self, observation, state=None, episode_start=None, deterministic=True):
        obs = np.asarray(observation, dtype=np.float32).reshape(1, -1)
        s_tensor = torch.tensor(obs, device=self.device)
        with torch.no_grad():
            act = self.ode.sample_action(s_tensor, deterministic=deterministic).cpu().numpy()[0]
        if self.is_discrete:
            return int(np.argmax(act)), None
        return act, None

    # ------------------------------------------------------------------ save / load
    def save(self, path):
        path = Path(path)
        path = path if path.suffix == ".zip" else Path(str(path) + ".zip")
        meta = {
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "is_discrete": self.is_discrete,
            "flow_steps": self.flow_steps,
            "hidden_dims": self.hidden_dims,
        }
        weights = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("meta.pkl", pickle.dumps(meta))
            buf = io.BytesIO()
            torch.save(weights, buf)
            z.writestr("weights.pt", buf.getvalue())

    @classmethod
    def load(cls, path, device="cpu", **_):
        path = Path(path)
        path = path if path.suffix == ".zip" else Path(str(path) + ".zip")
        with zipfile.ZipFile(path) as z:
            meta = pickle.loads(z.read("meta.pkl"))
            weights_bytes = z.read("weights.pt")

        self = cls.__new__(cls)
        self.device = torch.device(device)
        self.observation_space = meta["observation_space"]
        self.action_space = meta["action_space"]
        self.state_dim = meta["state_dim"]
        self.action_dim = meta["action_dim"]
        self.is_discrete = meta.get("is_discrete", False)
        self.flow_steps = meta["flow_steps"]
        self.hidden_dims = meta["hidden_dims"]
        self.policy = None

        self.actor = FlowVelocityActor(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.critic = TwinCritic(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)

        weights = torch.load(io.BytesIO(weights_bytes), map_location=self.device)
        self.actor.load_state_dict(weights["actor"])
        self.critic.load_state_dict(weights["critic"])
        self.actor.eval()
        self.critic.eval()
        self.ode = FlowODE(self.actor, num_steps=self.flow_steps)
        return self