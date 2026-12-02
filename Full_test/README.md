# Full_test

The four benchmark models, each with a SimBa version. Run everything from inside this folder.

## Running

```
python run.py all                                # everything: 4 models x SimBa off/on x 5 seeds, then summary
python run.py all ppo rql --jobs 4               # only some models, 4 runs at a time
python run.py train ppo                          # PPO, seeds 0-4
python run.py train ppo --simba --seeds 0 1      # PPO + SimBa, 2 seeds
python run.py eval ppo --simba                   # 50 held-out episodes per seed
python run.py summary                            # IQM + 95% bootstrap CI over seeds
```

Models: `ppo`, `ppo-plus`, `rql`, `q-lambda`. Options: `--seeds` (default 0 1 2 3 4),
`--steps` (default 150,000, half of profile_test's 300k to fit our compute), `--episodes` (default 50), `--jobs` (for `all`, default 1).
Hyperparameters come from `profile_test/variables.py`. The defaults follow the midterm plan:
5 seeds, 50 evaluation episodes, interquartile mean (IQM) with bootstrapped confidence intervals,
reporting crash rate and time to exit next to exit rate.

`all` starts every (model, SimBa, seed) run as its own process, which also keeps PPO+ SimBa and
non-SimBa apart. It skips any run whose model or eval result already exists, so you can stop it
and start it again later. To redo a run, delete its file in `trained/` or `results/eval/`. Each
run's output goes to `results/logs/`, and the console only shows start / done lines.

### Quick test run

To check that everything works end to end before the real run, train tiny versions of all
4 models x SimBa off/on into a separate folder, so they don't get mixed into (or skipped by)
the real results:

```
python run.py all --seeds 0 1 --steps 5000 --episodes 5 --jobs 8 --out test_run
```

The numbers mean nothing at 5k steps. You're looking for every run printing `[done]`, no
`[FAILED]`, and a table at the end. Delete `test_run/` afterwards.

Outputs:

| File | What |
| --- | --- |
| `trained/ppo_simba_s0.zip` | model (+ `_obs_norm.npz` for SimBa) |
| `results/train/ppo_simba_s0.csv` | one row per training episode, for learning curves |
| `results/eval/ppo_simba_s0.csv` | that run's evaluation row |
| `results/eval.csv` | all evaluation rows together (rebuilt by `summary`) |
| `results/logs/ppo_simba_s0_train.log` | that run's console output (`all` only) |
| `results/summary.md` | comparison table (IQM [95% CI]) plus SimBa on minus off differences |

## Copied models (unchanged)

| Model | Files | Copied from |
| --- | --- | --- |
| PPO | none, it's `stable_baselines3.PPO` | |
| PPO+ | `ppo_plus/`, `ppo_plus_wrapper.py` | `profile_test/` |
| Reversal Q (RQL) | `rql_model.py`, `rql_wrapper.py` | `profile_test/` |
| Q(lambda)-C51 | `q_lambda_agent.py` | `docs/research/test_code/` |

`ppo_plus_wrapper.py` still imports `profile_test_environment` and `train` from `profile_test/`.
`simba.py` puts that folder on the import path, so import a `*_simba` file (or `simba`) first.

## SimBa versions

| Without SimBa | With SimBa | File |
| --- | --- | --- |
| `PPO` | `PPO_SimBa` | `ppo_simba.py` |
| `PPOPlus` | `PPOPlus_SimBa` | `ppo_plus_simba.py` |
| `RQL` | `RQL_SimBa` | `rql_simba.py` |
| `QLambdaAgent` | `QLambdaAgent_SimBa` | `q_lambda_simba.py` |

Each SimBa class is created, trained, saved and loaded exactly like the original. The only
differences:

- The hidden MLPs are replaced with SimBa residual blocks (`simba.py`, `simba_flax.py` for PPO+).
  Same width as the original (256), 2 blocks.
- Observations are normalized with a running mean and variance, clipped to +/-10.
  The stats update during training only.
- `predict()` / `act()` still take raw observations.
- `save()` writes an extra `NAME_obs_norm.npz` next to the model, and `load()` reads it back.
  Keep the two files together.

Train SimBa and non-SimBa PPO+ in separate processes (`run.py all` already does, and so does
running `train` once per version). The SimBa network classes are only swapped in while PPO+
builds its networks.

`ppo_plus/tracking.py` was changed in one place: `wandb` is imported inside `setup_wandb()`
instead of at the top, so PPO+ runs without wandb installed (W&B logging is turned off anyway).
