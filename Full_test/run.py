"""
Train, evaluate and summarize the models, with or without SimBa. Run from inside Full_test:

    python run.py all                                # everything: 4 models x SimBa off/on x 5 seeds
    python run.py all ppo rql --jobs 4               # only some models, 4 runs at a time
    python run.py train ppo                          # PPO, seeds 0-4
    python run.py train ppo --simba --seeds 0 1      # PPO + SimBa, 2 seeds
    python run.py eval ppo --simba                   # 50 held-out episodes per seed
    python run.py summary                            # IQM + 95% bootstrap CI over seeds -> results/summary.md

Models: ppo, rql, q-lambda (discrete actions), ppo-plus (continuous actions).
Hyperparameters come from profile_test/variables.py (TRAIN["settings"]), same for both versions.
Defaults follow the midterm plan: 5 seeds, 50 evaluation episodes, IQM with bootstrapped CIs,
focusing on crash rate and time to exit.

`all` runs every (model, SimBa, seed) as its own process (PPO+ needs SimBa and non-SimBa in
separate processes), skips runs whose model / eval result already exist so it can be stopped
and restarted, and writes each run's output to results/logs/.

Files:
  trained/ppo_simba_s0.zip            the model (+ ppo_simba_s0_obs_norm.npz for SimBa)
  results/train/ppo_simba_s0.csv      one row per training episode, for learning curves
  results/eval/ppo_simba_s0.csv       one evaluation row per (model, simba, seed)
  results/eval.csv                    all evaluation rows together (rebuilt by summary)
  results/summary.md                  the comparison table
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import simba  # first: puts profile_test on the import path
import gymnasium as gym
import numpy as np
import variables as v
from profile_test_environment import make_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

# PPO uses discrete lane change / speed actions like RQL and Q(lambda). with continuous steering it never
# reached the exit in 50k steps, the older discrete PPO in profile_test does. PPO+ only supports continuous
ACTION_TYPE = {"ppo": "discrete", "ppo-plus": "continuous", "rql": "discrete", "q-lambda": "discrete"}
OUTCOMES = ["made exit", "crashed", "off road", "spun out", "missed exit", "timed out"]
HERE = Path(__file__).resolve().parent
def set_output(folder):
    """Where trained/ and results/ go. --out changes it so test runs don't mix with the real ones."""
    global OUT, TRAINED, RESULTS, EVAL_DIR, EVAL_CSV, LOGS
    OUT = Path(folder).resolve()
    TRAINED, RESULTS = OUT / "trained", OUT / "results"
    EVAL_DIR, EVAL_CSV, LOGS = RESULTS / "eval", RESULTS / "eval.csv", RESULTS / "logs"


set_output(HERE)
EVAL_SEED = 10_000  # far from the training seeds so evaluation roads are unseen
SEEDS = [0, 1, 2, 3, 4]  # midterm plan: at least 5 seeds per model
EVAL_EPISODES = 50       # midterm plan: 50+ evaluation episodes
STEPS = 300_000          # same as profile_test (TRAIN["max_steps"]) and the benchmark runs; same for every run
BOOTSTRAPS = 2000


def run_name(model, use_simba, seed):
    return model.replace("-", "_") + ("_simba" if use_simba else "") + f"_s{seed}"


def model_path(model, use_simba, seed):
    return TRAINED / (run_name(model, use_simba, seed) + (".pth" if model == "q-lambda" else ".zip"))


def model_class(model, use_simba):
    if model == "ppo":
        from stable_baselines3 import PPO
        from ppo_simba import PPO_SimBa
        return PPO_SimBa if use_simba else PPO
    if model == "ppo-plus":
        from ppo_plus_wrapper import PPOPlus
        from ppo_plus_simba import PPOPlus_SimBa
        return PPOPlus_SimBa if use_simba else PPOPlus
    if model == "rql":
        from rql_wrapper import RQL
        from rql_simba import RQL_SimBa
        return RQL_SimBa if use_simba else RQL
    from q_lambda_agent import QLambdaAgent
    from q_lambda_simba import QLambdaAgent_SimBa
    return QLambdaAgent_SimBa if use_simba else QLambdaAgent


def new_env(model):
    v.YOU["driver"] = "model"
    v.TRAIN["action_type"] = ACTION_TYPE[model]
    return make_env(max_seconds=v.TRAIN["max_life_seconds"])


class EpisodeLog(gym.Wrapper):
    """Writes one CSV row per finished training episode: step, reward, length, outcome.
    Also prints a progress line every 5% of the total steps (shows up in results/logs/) with the
    speed so far and the time left for the whole run."""

    def __init__(self, env, path, total_steps, resume=None):
        """resume: the "log" part of an RQL checkpoint. keeps the CSV rows up to that step and appends"""
        super().__init__(env)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = ["step", "episode", "reward", "length", "outcome", "wall_seconds"]
        kept = []
        if resume and path.exists():
            with open(path, newline="") as f:
                kept = [r for r in csv.reader(f) if r and r[0] != "step" and int(r[0]) <= resume["steps"]]
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerows([header] + kept)
        self.file.flush()
        self.steps, self.episodes = (resume["steps"], resume["episodes"]) if resume else (0, 0)
        self.start = time.time() - (resume["wall"] if resume else 0.0)
        self.total, self.every = total_steps, max(1, total_steps // 20)
        self.recent = deque((r[4] for r in kept), maxlen=100)  # outcomes of the last 100 episodes

    def progress(self):
        hours = (time.time() - self.start) / 3600
        left = max(0.0, hours * (self.total - self.steps) / self.steps)  # PPO+ can overshoot the total
        per_hour = self.steps / hours if hours else 0.0
        exits = f", made exit {100 * self.recent.count('made exit') / len(self.recent):.0f}% of last " \
                f"{len(self.recent)} episodes" if self.recent else ""
        print(f"step {self.steps:,} / {self.total:,} ({100 * self.steps / self.total:.0f}%), "
              f"{per_hour:,.0f} steps/h, {hours:.2f} h elapsed, ~{left:.2f} h left{exits}", flush=True)

    def reset(self, **kwargs):
        self.reward = self.length = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        self.length += 1
        self.reward += reward
        if terminated or truncated:
            self.episodes += 1
            outcome = info.get("outcome") or "timed out"
            self.recent.append(outcome)
            self.writer.writerow([self.steps, self.episodes, round(self.reward, 3), self.length,
                                  outcome, round(time.time() - self.start, 1)])
            self.file.flush()
        if self.steps % self.every == 0:
            self.progress()
        return obs, reward, terminated, truncated, info


# ------------------------------------------------------------------ RQL checkpoints (resume after a crash)
CHECKPOINT_EVERY = int(os.environ.get("RQL_CHECKPOINT_EVERY", 15_000))  # ~10 min of RQL. the others finish in one go


def checkpoint_path(model, use_simba, seed):
    return TRAINED / (run_name(model, use_simba, seed) + ".ckpt.pt")


def save_rql_checkpoint(agent, log, path):
    """Everything RQL.learn() needs to carry on: networks, optimizers, replay buffer, step count,
    SimBa obs stats, random states, and the EpisodeLog counters. Written to a temp file first so a
    crash during the save can't leave a broken checkpoint."""
    import random
    import torch
    buf, n = agent.replay_buffer, agent.replay_buffer.size
    rms = getattr(agent, "obs_rms", None)  # RQL_SimBa only, the VecNormalize stats
    state = {
        "num_timesteps": agent.num_timesteps,
        "nets": {k: getattr(agent, k).state_dict() for k in ("actor", "critic", "target_critic",
                                                              "actor_optim", "critic_optim")},
        "buffer": {"ptr": buf.ptr, "size": n, **{k: getattr(buf, k)[:n].copy() for k in
                                                  ("states", "actions", "rewards", "next_states", "dones")}},
        "obs_rms": (rms.mean, rms.var, rms.count) if rms is not None else None,
        "log": {"steps": log.steps, "episodes": log.episodes, "wall": time.time() - log.start},
        "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    print(f"checkpoint at step {agent.num_timesteps:,} -> {path.name}", flush=True)


def load_rql_checkpoint(agent, state):
    import random
    import torch
    for k, sd in state["nets"].items():
        getattr(agent, k).load_state_dict(sd)
    buf, b = agent.replay_buffer, state["buffer"]
    for k in ("states", "actions", "rewards", "next_states", "dones"):
        getattr(buf, k)[:b["size"]] = b[k]
    buf.ptr, buf.size = b["ptr"], b["size"]
    if state["obs_rms"] is not None:  # same object as the VecNormalize env's stats, so set it in place
        agent.obs_rms.mean, agent.obs_rms.var, agent.obs_rms.count = state["obs_rms"]
    agent.num_timesteps = state["num_timesteps"]
    rng = state["rng"]
    torch.set_rng_state(rng["torch"]), np.random.set_state(rng["numpy"]), random.setstate(rng["random"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


class RQLCheckpoint:
    """Just enough of an SB3 callback for RQL.learn(): saves a checkpoint every CHECKPOINT_EVERY steps."""

    def __init__(self, path, log):
        self.path, self.log = path, log

    def init_callback(self, model):
        self.model = model

    def on_training_start(self, *_):
        pass

    def update_locals(self, *_):
        pass

    def on_step(self):
        if self.model.num_timesteps % CHECKPOINT_EVERY == 0:
            save_rql_checkpoint(self.model, self.log, self.path)
        return True

    def on_training_end(self):
        pass


def train(model, use_simba, seed, steps):
    cls, path = model_class(model, use_simba), model_path(model, use_simba, seed)
    TRAINED.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_path(model, use_simba, seed)
    resume = None
    if model == "rql" and ckpt.exists():
        import torch
        resume = torch.load(ckpt, map_location="cpu", weights_only=False)
        print(f"resuming {path.stem} from checkpoint at step {resume['num_timesteps']:,}", flush=True)
    logs = []  # the EpisodeLog, so the RQL checkpoint can save its counters
    make = lambda: logs.append(EpisodeLog(new_env(model), RESULTS / "train" / (run_name(model, use_simba, seed) + ".csv"),
                                          steps, resume["log"] if resume else None)) or logs[-1]
    print(f"training {path.stem} for {steps:,} steps", flush=True)

    if model == "q-lambda":  # not an SB3-style class, so it gets the plain loop from q_lambda_agent.py
        import random
        import torch
        random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
        env = make()
        agent = cls(env.observation_space.shape[0], env.action_space.n)
        obs, _ = env.reset(seed=seed)
        for step in range(1, steps + 1):
            epsilon = max(0.05, 1.0 - step / (steps * 0.8))
            action = agent.act(obs, epsilon)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.remember(obs, action, reward, next_obs, terminated, truncated, epsilon)
            agent.update()
            obs = env.reset()[0] if terminated or truncated else next_obs
    else:
        env = VecMonitor(DummyVecEnv([make]), info_keywords=("outcome",))
        env.seed(seed + (resume["num_timesteps"] if resume else 0))  # resumed runs get new roads, not a replay
        if model == "ppo":
            policy_kwargs = {"net_arch": [256, 256], **v.TRAIN["policy_kwargs"]["PPO"]}
            # cpu: SB3's PPO with a small MLP is slower on GPU (RQL / Q(lambda) use the GPU if there is one)
            agent = cls("MlpPolicy", env, gamma=v.TRAIN["gamma"], seed=seed, policy_kwargs=policy_kwargs,
                        device="cpu", **v.TRAIN["settings"]["PPO"])
        else:
            settings = dict(v.TRAIN["settings"]["PPOPlus" if model == "ppo-plus" else "RQL"])
            if model == "ppo-plus":
                settings["total_steps"] = steps  # PPO+ reads its length from here, not from learn()
            agent = cls(None, env, gamma=v.TRAIN["gamma"], seed=seed, **settings)
        if model == "rql":
            if resume:
                load_rql_checkpoint(agent, resume)
            agent.learn(steps, callback=RQLCheckpoint(ckpt, logs[-1]))
        else:
            agent.learn(steps)
    agent.save(path)
    ckpt.unlink(missing_ok=True)  # finished, the checkpoint isn't needed any more
    print(f"saved {path.relative_to(OUT)}", flush=True)  # relative, so logs don't carry this machine's paths


def evaluate(model, use_simba, seed, episodes):
    cls, path = model_class(model, use_simba), model_path(model, use_simba, seed)
    env = new_env(model)
    if model == "q-lambda":
        agent = cls(env.observation_space.shape[0], env.action_space.n)
        agent.load(path)
        act = agent.act
    else:
        agent = cls.load(path)
        act = lambda obs: agent.predict(obs, deterministic=True)[0]

    outcomes, rewards, exit_times = Counter(), [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED + i)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(act(obs))
            total += reward
            done = terminated or truncated
        outcome = info.get("outcome") or "timed out"
        outcomes[outcome] += 1
        rewards.append(total)
        if outcome == "made exit":
            exit_times.append(env.unwrapped.time)

    row = {"model": model, "simba": "on" if use_simba else "off", "seed": seed, "episodes": episodes,
           **{o: round(100 * outcomes[o] / episodes, 1) for o in OUTCOMES},
           "avg_reward": round(float(np.mean(rewards)), 3),
           "avg_seconds_to_exit": round(float(np.mean(exit_times)), 1) if exit_times else ""}
    save_eval_row(row)
    print(f"{path.stem}: " + ", ".join(f"{o} {row[o]}%" for o in OUTCOMES if row[o]) +
          f", avg reward {row['avg_reward']}", flush=True)


def eval_path(model, use_simba, seed):
    return EVAL_DIR / (run_name(model, use_simba, seed) + ".csv")


def save_eval_row(row):
    """One file per run, so parallel runs never write to the same file. summary() combines them."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(eval_path(row["model"], row["simba"] == "on", row["seed"]), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


# ------------------------------------------------------------------ summary: IQM + bootstrap CI
def iqm(x):
    """Interquartile mean: drop the lowest and highest 25% (same cut as scipy trim_mean(x, 0.25))."""
    x = np.sort(np.asarray(x, dtype=float))
    cut = int(0.25 * len(x))
    return x[cut:len(x) - cut].mean()


def bootstrap_ci(groups, fn, rng):
    """95% percentile CI of fn(*groups), resampling the seeds in each group with replacement."""
    stats = [fn(*(rng.choice(g, len(g)) for g in groups)) for _ in range(BOOTSTRAPS)]
    return np.percentile(stats, [2.5, 97.5])


def summary():
    rows = []
    for path in sorted(EVAL_DIR.glob("*.csv")):
        with open(path, newline="") as f:
            rows += list(csv.DictReader(f))
    if not rows:
        sys.exit(f"no evaluation results in {EVAL_DIR}, run eval first")
    with open(EVAL_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["simba"]), []).append(r)
    stat = lambda rs, key: np.array([float(r[key]) for r in rs if r[key] != ""])
    rng = np.random.default_rng(0)

    def cell(x, unit=""):
        if not len(x):
            return "-"
        lo, hi = bootstrap_ci([x], iqm, rng)
        return f"{iqm(x):.1f}{unit} [{lo:.1f}, {hi:.1f}]"

    lines = ["IQM over seeds with 95% bootstrap CI [low, high]. Every seed is evaluated on the same "
             "held-out roads. Time to exit only counts episodes that made the exit.", "",
             "| Model | SimBa | Seeds | Made exit | Crashed | Time to exit (s) | Off road / spun out | "
             "Missed exit | Timed out | Avg reward |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for model in ACTION_TYPE:
        for simba_on in ("off", "on"):
            rs = groups.get((model, simba_on))
            if not rs:
                continue
            off_road = stat(rs, "off road") + stat(rs, "spun out")
            lines.append(f"| {model} | {simba_on} | {len(rs)} | {cell(stat(rs, 'made exit'), '%')} | "
                         f"{cell(stat(rs, 'crashed'), '%')} | {cell(stat(rs, 'avg_seconds_to_exit'))} | "
                         f"{cell(off_road, '%')} | {cell(stat(rs, 'missed exit'), '%')} | "
                         f"{cell(stat(rs, 'timed out'), '%')} | {cell(stat(rs, 'avg_reward'))} |")

    lines += ["", "SimBa on minus off (IQM difference, 95% bootstrap CI). A CI that doesn't cross 0 is likely a "
              f"real difference (only {len({r['seed'] for r in rows})} seeds, so treat it as rough). Higher exit rate and lower crash rate / time to exit are better.", "",
              "| Model | Made exit (points) | Crashed (points) | Time to exit (s) |", "| --- | --- | --- | --- |"]
    diff = lambda on, off: iqm(on) - iqm(off)
    for model in ACTION_TYPE:
        if (model, "off") not in groups or (model, "on") not in groups:
            continue
        cells = []
        for key in ("made exit", "crashed", "avg_seconds_to_exit"):
            on, off = stat(groups[(model, "on")], key), stat(groups[(model, "off")], key)
            if len(on) and len(off):
                lo, hi = bootstrap_ci([on, off], diff, rng)
                cells.append(f"{diff(on, off):+.1f} [{lo:+.1f}, {hi:+.1f}]")
            else:
                cells.append("-")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    (RESULTS / "summary.md").write_text(text, encoding="utf-8")
    print(text)


# ------------------------------------------------------------------ all: every run in its own process
def run_job(model, use_simba, seed, steps, episodes, threads):
    """Train (unless the model exists) then evaluate (unless the result exists), each in a new process.
    Separate processes keep PPO+ SimBa / non-SimBa apart and let runs go in parallel."""
    name = run_name(model, use_simba, seed)
    LOGS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
           # JAX (PPO+) grabs 75% of GPU memory per process by default, so parallel runs would run out
           "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
           "PYTHONUNBUFFERED": "1"}  # write to the log as it happens, not only when the run ends
    base = [sys.executable, str(HERE / "run.py")]
    flags = [model, "--seeds", str(seed), "--out", str(OUT)] + (["--simba"] if use_simba else [])
    steps_todo = [("train", model_path(model, use_simba, seed), ["--steps", str(steps)]),
                  ("eval", eval_path(model, use_simba, seed), ["--episodes", str(episodes)])]
    for command, done_file, extra in steps_todo:
        if done_file.exists():
            print(f"[skip] {command} {name}: {done_file.name} already exists", flush=True)
            continue
        print(f"[start] {command} {name}", flush=True)
        start = time.time()
        with open(LOGS / f"{name}_{command}.log", "w") as log:
            code = subprocess.run(base + [command] + flags + extra, cwd=HERE, env=env,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        minutes = (time.time() - start) / 60
        if code:
            print(f"[FAILED] {command} {name} after {minutes:.1f} min, see results/logs/{name}_{command}.log",
                  flush=True)
            return
        print(f"[done] {command} {name} in {minutes:.1f} min", flush=True)


def run_all(models, seeds, steps, episodes, jobs):
    jobs_list = [(m, s, seed) for m in models for seed in seeds for s in (False, True)]
    threads = max(1, (os.cpu_count() or 1) // jobs)
    print(f"{len(jobs_list)} runs ({', '.join(models)} x SimBa off/on x seeds {seeds}), "
          f"{jobs} at a time, {steps:,} steps, {episodes} eval episodes. Logs in {LOGS}", flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda j: run_job(*j, steps, episodes, threads), jobs_list))
    summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["all", "train", "eval", "summary"])
    parser.add_argument("models", nargs="*", metavar="model",
                        help=f"{', '.join(ACTION_TYPE)} (train/eval: exactly one; all: any, default every model)")
    parser.add_argument("--simba", action="store_true", help="use the SimBa version (train/eval)")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="seeds to run (default: 0 1 2 3 4)")
    parser.add_argument("--steps", type=int, default=STEPS, help=f"training steps (default {STEPS})")
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES, help="eval episodes (default 50)")
    parser.add_argument("--jobs", type=int, default=1, help="all: runs at the same time (default 1)")
    parser.add_argument("--out", default=str(HERE),
                        help="folder for trained/ and results/ (default: Full_test). Use a separate one for test runs")
    args = parser.parse_args()
    set_output(args.out)
    bad = [m for m in args.models if m not in ACTION_TYPE]
    if bad:
        parser.error(f"unknown model {bad}, choose from {', '.join(ACTION_TYPE)}")
    if args.command == "summary":
        summary()
    elif args.command == "all":
        run_all(args.models or list(ACTION_TYPE), args.seeds, args.steps, args.episodes, max(1, args.jobs))
    elif len(args.models) != 1:
        parser.error(f"{args.command} needs exactly one model: {', '.join(ACTION_TYPE)}")
    else:
        for seed in args.seeds:
            if args.command == "train":
                train(args.models[0], args.simba, seed, args.steps)
            else:
                evaluate(args.models[0], args.simba, seed, args.episodes)
