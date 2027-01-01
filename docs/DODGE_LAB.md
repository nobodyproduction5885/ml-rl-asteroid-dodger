# Asteroid Dodger experiment guide

Run from the repository root with Python 3.11 or newer.

```sh
python -I -B -S scripts/dodge_lab.py --seed 25001 --size 24
```

The command uses the project's small NumPy fallback and runs the experiment
tests before starting. A failed test stops the run. The final line points to
a self-contained HTML report. Each run gets a fresh directory under
`dodge-reviews` beside the checkout. Use `--output PATH` for another parent
outside the checkout. Keep reports local. Nothing is uploaded or promoted.

## How to review a run

1. Check held-out clears and mean reward against the previous planner and
   random control. A clear means the ship reached 320 ticks without a hit.
   Every safe tick earns 1 and a collision costs 100 on its final tick.
2. Start with the first replay. The largest reward losses against the
   baseline appear first. Pick another seed, scrub the timeline or change
   playback speed to inspect a near miss. A stopped ship has finished.
   A white dot strictly inside the box triggers a hit. The artwork can
   overlap without a hit under the current simulator rules.
3. Inspect the tuning table. Shorter lookahead reacts later. Larger margins
   reserve more space and can rule out narrow escapes. Movement counts are
   commands issued, including moves clipped at a wall.
4. Copy [the grid](../configs/sweeps/dodge-lab.json) to a local JSON file.
   Adjust one axis and pass its path with `--grid`. Use distinct integers
   for lookahead (1–60 ticks) and margin (0–60 pixels), up to 64 combinations.
   Preserve failing seeds as regression cases. Once results influence a
   change, run a fresh evaluation with a disjoint seed range.

## What the generator measures

The [runner](../scripts/dodge_lab.py) expands the grid with the project's
sweep loader. A candidate searches for a nearby gap clear of visible
incoming rocks, checking the route against their predicted positions.
When no straight path preserves the requested margin, the candidate tracks
reachable positions tick by tick. It can wait or turn between falling rocks.
In this fallback the simulator's exact collision boundary takes precedence
over the extra margin. For each position it keeps the path with the fewest
moves, preferring earlier moves on ties. If every route eventually fails,
it takes the first action of a path that survives the longest.

The baseline is the previous straight-gap planner with a 14-tick window
and 5-pixel margin. It reacts to the nearest threat when it finds no gap.
The random control uses a separate stream so actions cannot change spawns.
The five prior failures in the regression tests measure a fixed 20-tick
candidate. The sweep still selects its winner from tuning scores alone.

| Scenario | Asteroids | Fall speed in pixels per tick |
| --- | ---: | ---: |
| Drift | 4 | 5 |
| Rush | 8 | 8 |
| Storm | 12 | 11 |

For each scenario, the first `--size` seeds from `--seed` tune the candidates.
The next equally sized block tests the selected policy and both controls.
The same seed is reused across scenarios. With the command above, seeds
25001–25024 tune and 25025–25048 evaluate. The 72 test episodes therefore
represent 24 distinct seeds. The size limit is 50 per block.
Ranking uses clears, mean reward, fewer movement commands and then grid
order. Holdout results never choose the winner. The runner reports a
regression even when the software tests pass.

`results.json` records settings, seed blocks, tuning scores, per-trial
outcomes, paired frame data, Python version, OS, checkout HEAD if available
and an input fingerprint. HEAD alone cannot identify uncommitted changes.
Archive the grid and exact source alongside a run when reproducing a
result. This is a heuristic search using simulator state, with no DQN
training, checkpoint loading, telemetry or external services.

## Compare CPU neural agents

Use a dedicated Python environment with NumPy and PyTorch. The comparison
requires support for loading weights with `weights_only=True`. The original
offline sweep above still works without either package.

```sh
python -I -B scripts/compare_dqn.py --seed 45001 --size 24 --episodes 32
```

The command runs the planner and neural regression tests first. It trains
one Deep Q-Network (DQN) per difficulty because the observation length
depends on the number of asteroids. Each uses one CPU thread and a fixed
episode budget. The final weights are saved, reloaded and checked for
finite values and exact equality before greedy evaluation. A failed load
stops the comparison. Keep the three weight files and both reports local.

With the example command the training environments and agents use seeds
45001 through 45003. Evaluation uses 45004 through 45027 on each level.
The two earlier Storm failures, 25027 and 25039, are separate regression
cases. Change the seed range when using the results to tune a new model.
Use 2–200 training episodes per level and 1–50 evaluation seeds.

The table compares random actions, the earlier 18-tick planner, a 24-tick
challenger and the DQN. Both planners use 12 pixels of extra clearance.
Use the right-hand selector to replay either challenger or DQN against the
baseline on the same seed. The DQN sees the normalized observation while
the planners use visible coordinates and known game mechanics. This
compares outcomes under different information and compute budgets.
The JSON file records each training return, update count, checkpoint
digest, library versions and held-out results. No winner is promoted.
