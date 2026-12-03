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
`--steps` (default 300,000, same as profile_test), `--episodes` (default 50), `--jobs` (for `all`, default 1).
Hyperparameters come from `profile_test/variables.py`. The defaults follow the midterm plan:
5 seeds, 50 evaluation episodes, interquartile mean (IQM) with bootstrapped confidence intervals,
reporting crash rate and time to exit next to exit rate.

`all` starts every (model, SimBa, seed) run as its own process, which also keeps PPO+ SimBa and
non-SimBa apart. It skips any run whose model or eval result already exists, so you can stop it
and start it again later. To redo a run, delete its file in `trained/` or `results/eval/`. Each
run's output goes to `results/logs/`, and the console only shows start / done lines. Training
logs print a progress line every 5% with the speed (steps/h), the time left for that run, and the
exit rate over the last 100 episodes.

RQL is the slowest model at about 3 h per run so it saves a checkpoint to `trained/NAME.ckpt.pt`
every 15,000 steps, which has the networks, optimizers, replay buffer, SimBa stats, random states
and log counters. If the run dies just run the same command again and it picks up from the last
checkpoint and keeps adding to the same training CSV. The checkpoint gets deleted once the model
is saved. Set `RQL_CHECKPOINT_EVERY` to change how often it saves. The other models finish in one
go so they don't checkpoint and start over if they die.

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

## Copied models

| Model | Files | Copied from | Changed since copying |
| --- | --- | --- | --- |
| PPO | none, it's `stable_baselines3.PPO` | | |
| PPO+ | `ppo_plus/`, `ppo_plus_wrapper.py` | `profile_test/` | `tracking.py` only (see below) |
| Reversal Q (RQL) | `rql_model.py`, `rql_wrapper.py` | `profile_test/` | yes: fixes, e.g. the actor's Q-guidance now gets gradients (`generate()`), flow reversal stops at each sample's own time, and the action blow-up fix below |
| Q(lambda)-C51 | `q_lambda_agent.py` | `docs/research/test_code/` | yes: `signed_targets()` batches `signed_target()` for speed (checked to match the loop to ~1e-6) |

The `profile_test/` and `docs/` copies are the older versions. Don't train with them.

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
  The stats update during training only. PPO, PPO+ and RQL get this from SB3's `VecNormalize`;
  Q(lambda) does it itself. Q(lambda) and RQL store raw observations in replay and normalize them
  with the current stats when a batch is sampled, since normalizing before storing left old
  transitions stuck on whatever stats they were stored with.
- `predict()` / `act()` still take raw observations.
- RQL-SimBa's actor uses a Q-guidance weight of 1.0 instead of 0.1 (see Known issues).
- `save()` writes an extra `NAME_obs_norm.npz` next to the model, and `load()` reads it back.
  Keep the two files together.

Train SimBa and non-SimBa PPO+ in separate processes (`run.py all` already does, and so does
running `train` once per version). The SimBa network classes are only swapped in while PPO+
builds its networks.

`ppo_plus/tracking.py` was changed in one place: `wandb` is imported inside `setup_wandb()`
instead of at the top, so PPO+ runs without wandb installed (W&B logging is turned off anyway).

## RQL action blow-up (fixed)

The first 300k-step RQL run diverged. Without SimBa, the flow actor's outputs grew ~100x per
integration step, to ~1e21 (one seed's weights went fully NaN), so the argmax froze on a single
action every step: two seeds crashed 100% of eval episodes, and the third "made" 26% only because
it always steered left. Nothing bounded the generated actions, so the Q-guidance loss kept pushing
them toward ever larger vectors the critic overrated. SimBa's LayerNorm hid it (those runs stayed
finite and used every action).

`rql_wrapper.py` now:
- clamps generated actions to [-1, 1] wherever the critic scores them (Q-target and Q-guidance,
  `ACTION_CLAMP`). This is the fix that stopped the blow-up
- stores the one-hot of the action the env actually ran in replay (warm-up already did), not
  the raw flow output
- clips actor and critic gradient norms at 10 (`MAX_GRAD_NORM`, same as Q(lambda))

Both RQL arms use this code, so their results are comparable. Retrain any RQL model trained
before this change.

## Known issues

Documented for the report rather than fixed, so every teammate runs the same code.

- **SimBa networks are much bigger** than the baselines (4x-wide residual MLPs), so SimBa vs
  no SimBa also compares parameter counts.
- **RQL and PPO+ treat the 120 s timeout as a real episode end** (no bootstrapping on
  truncation). PPO and Q(lambda) handle it correctly. Timeouts are rare: 0-1.7% of training
  episodes in a partial 300k run, almost all of them RQL.
- **SimBa made RQL much worse at first** as it only made the exit 1.3% of the time compared to 48%
  without SimBa and crashed in about 95% of eval episodes. Fixing the replay normalization didn't
  change that, and short 60k step tests showed the normalization was fine and the SimBa networks
  were the problem. RQL's actor loss is copying the replay buffer plus 0.1 x the critic's push
  toward better actions. The bigger SimBa actor copies the buffer so closely that 0.1 couldn't
  move it, so it kept copying its own early random driving. The critic then learned that the
  action barely matters since every episode crashed soon anyway, which left the actor with nothing
  to follow. `RQL_SimBa` now uses a weight of 1.0 (`Q_GUIDANCE_WEIGHT` in `rql_simba.py`, plain RQL
  keeps 0.1). With that 2 of 3 seeds learned (28% and 32% exit) but seed 2 still got stuck
  speeding into traffic and crashed 98% of the time, so the IQM is 20% compared to 48%.
- **PPO+-SimBa stores already-normalized observations in replay** (critic buffer 50k) so old
  transitions keep the stats from when they were stored. This wasn't fixed since PPO+ never makes
  the exit with or without SimBa.
- **RQL's critic is never trained at flow time t = 1.0** (`reverse_flow` rounds the sampled
  time down to 0.0-0.9) but is queried at t = 1.0 for the Q-target and the actor's guidance.
  Not yet tested whether this hurts.
- **PPO+ never reaches the exit** in our runs: it learns to stay on the road and drive the route,
  then crashes or drives past the angled exit ramp (continuous steering).
- **Design choices that make learning harder** (not bugs): RQL's actor loss weights Q-guidance
  at 0.1 against imitating the replay buffer; Q(lambda)'s epsilon decays over 80% of training
  and its C51 support is fixed at [-20, 20]; PPO+ only supports continuous actions while the
  others are discrete.
