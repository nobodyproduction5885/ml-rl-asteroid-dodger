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

## Compare training rewards

From a dedicated NumPy and PyTorch environment, run the complete CPU
experiment with one command.

```sh
python -I -B scripts/train_campaign.py --seed 72001 --size 24 --workers 3
```

The runner checks sensors, reward calculations, seed separation, model
selection and checkpoint integrity first. Each worker uses one PyTorch
thread. Omit `--workers` to train one model at a time. Use 1–3 workers
and 1–50 test seeds. The run directory holds 54 local weight files,
`results.json` and `review.html`. Keep them outside the checkout.

### What the networks see

Each sensor reports how soon a visible asteroid would hit a ship held at
a nearby horizontal position. The middle position is the ship's current
location. Sensors extend one player-speed increment at a time to each
side, with as many positions per side as asteroids in the level.
Outside the arena and at immediate impact the reading is 1. It falls
linearly to 1/16 at 16 ticks and is zero beyond that horizon. The inputs
use the game's geometry and speed. No planner actions are supplied.

Both networks learn through the same replay buffer and DQN architecture.
Each level and training seed uses the same starting weights and episode
layouts for both rewards. The training episode seed is
`(training_seed + 1) * 2**32 + episode`, starting at episode 1.

- **Scaled** divides the original game reward by 100.
- **Shaped** starts with that same value, subtracts 0.1 times the sensor
  reading at the intended position and subtracts 0.002 for a move.

Evaluation always uses the original game rewards. An episode ends on
impact or at 320 ticks. Longer survival gives more training transitions,
so the same episode budget can produce different update counts.

### How to read the results

1. The default training seeds are 72001–72003. The runner reloads
   checkpoints at 32, 48 and 72 episodes, checks each digest and rejects
   non-finite parameters. Each checkpoint flies validation seeds
   72004–72011. The table shows validation clears at each stage.
2. Each training seed contributes one checkpoint per level and reward.
   Rank by clears, then mean reward, fewer moves, earlier checkpoint
   and lower seed. A star marks the validation winner across the three
   seeds for that level and reward.
3. After all selections are fixed, the runner scores each seed's chosen
   checkpoint on 72012–72035. Compare the Test column across seeds to see
   how stable the results are. The headline table and replays use the
   starred models. They cover 72 flights on 24 distinct seeds across
   three levels. The planner and random control use those same flights.
4. Switch the right ship between Shaped and Scaled. The current flight
   stays selected when the list reorders by reward difference. Inspect
   the largest losses against the 18-tick planner before changing a reward.

The campaign has different observations, training budgets and seed ranges
from the raw-input comparison. Use a fresh disjoint seed range for a new
test after using the previous test results to change the experiment.

## Storm curriculum

Run from the source checkout with NumPy and CPU PyTorch available.

```sh
python -I -B scripts/storm_curriculum.py --seed 96001 --size 24 --workers 3
```

This runs the curriculum regression tests, trains nine networks, verifies
27 checkpoints and plays the evaluation flights automatically. Use one to
three workers and one to 50 test seeds. Each worker uses one PyTorch
thread. Keep the weight files, JSON results and offline replay local.

### Flight patterns

Every layout has 12 rocks, so a single model can use the same 25 risk
sensors across all stages. Each episode lasts at most 320 ticks.

| Pattern | Descent per tick | Challenge |
| --- | ---: | --- |
| Warmup | 5 px | Slow random rocks, training only |
| Storm | 11 px | Original random Storm environment |
| Gates | 10 px | Each row shifts a 110 px opening by 35–50 px |
| Slalom | 13 px | An 80 px opening alternates sides, shifting by 50–70 px |

The two new patterns precompute each row from the seed. Only the central
gap fits the 50 px ship. The usable range for its left edge is 60 px in
Gates and 30 px in Slalom. The simulator tests the bottom point of each
rock. Position, speed and collision rules are identical for all pilots.

### Training and evaluation

The three methods start with matched weights for each initialization
and use the same 96 layouts. They share the shaped reward and update
schedule from the training campaign.

- **Shuffled** randomizes the order of all 96 layouts.
- **Staged** presents 16 episodes each of Warmup, Storm, Gates and
  Slalom, followed by eight cycles of all four patterns.
- **Guided** uses the staged order. For episodes 1–64 the 18-tick planner
  supplies a suggested action. The chance of taking its action starts at
  75% and drops by 75/64 percentage points each episode. A different
  executed action incurs a 0.08 training penalty. From episode 65 onward
  the planner gives no new advice. Earlier transitions remain available
  for experience replay.

The default initialization seeds are 96001–96003. Checkpoints at episodes
32, 64 and 96 fly eight validation seeds (96004–96011) per pattern.
Rank by total clears, then mean reward, fewer movements, earlier checkpoint
and lower seed. Selection finishes before any test flight. On both
validation and test flights, the DQN chooses actions greedily using only
its sensors. Scoring uses the original game rewards.

The 72 default test flights use seeds 96012–96035 across three patterns.
The report shows the chosen policy per method and the preferred checkpoint
for every initialization. Check both the per-pattern clears and the spread
across seeds. A method can gain on Gates while losing on Storm. The groups
match episode counts, but longer survival produces more learning updates.
Guided training also uses extra planner computation. The experiment does
not separate the effects of action suggestions and the disagreement penalty.

## Failure replay

Pass the directory containing the curriculum report and its checkpoints.
For each subsequent generation pass the last replay directory instead.
Use only trusted local runs. The digest checks detect changed bytes,
but anyone who can replace the manifest can also replace its digest.

```sh
python -I -B scripts/storm_replay.py --source ../dodge-reviews/dodge-EXAMPLE
```

The command runs regression tests and makes a separate output directory.
It copies and verifies either the guided model or the previous winner.
All training, selection and gameplay run on the CPU without a display.
Keep the reports, manifests and weights together outside the checkout.
The printed HTML file works offline.

### Training

Each of four rounds tries 12 ordinary Storm layouts and 12 groups of
three Ambush layouts. Ambush aims two to five staggered rocks at the
opening lane and its flanks. It fixes the entire opening before play.
Within each group, take the earliest collision that a planner can avoid
from the start. A planner clear does not guarantee every state along
the neural trajectory can still be rescued. Skip groups with no planner
clear. Use successful layouts for planner demonstrations too.

Ambush starts at tier 2. A clear rate of at most 25% on the selected
Ambush layouts lowers the tier. At least 75% raises it. Empty samples
leave it unchanged. Tiers 1 through 4 increase speed from 9 to 12 pixels
per tick and tighten spacing. These deliberately difficult samples are
training feedback. The test always uses tier 3 with no adversarial search.

Recreate each failed flight from its seed and recorded actions. Check
the last 24 sensor readings against the original trajectory and ask a
16-tick planner for a correction where at least one next move looks safe.
Each round takes 180 optimizer steps. Each batch mixes 64 demonstration
states, 32 corrections accumulated so far (extra demonstrations if
empty) and 32 decisions from successful incumbent Gates and Slalom
flights. Mirror each example and swap left and right. The objective is
action imitation. Neural pilots fly unassisted during evaluation.

### Champion selection

Each checkpoint competes against the original incumbent on 16 seeds per
pattern. It must clear more Storm flights without reducing average Storm
reward and preserve every prior Gates and Slalom clear. Rank eligible
models by Storm clears and reward, breaking ties in favor of earlier
rounds. The best must pass the same rules on 24 fresh confirmation seeds.
Failing either check retains the incumbent. The report still shows the
strongest challenger when none qualifies.

The default first generation starts at 120001 or 1000 past the final
curriculum test seed, whichever is greater. Round starts are spaced 100
seeds apart and each uses at most 36 seeds. Rehearsal begins at offset
450, validation at 500, confirmation at 600 and final testing at 700.
Only after the decision do all three pilots fly the same four patterns
on 24 test seeds each (`--size` allows 1 to 50). Test results never
decide promotion. Inspect the per-pattern totals and paired regressions.
Retention on the two selection panels cannot guarantee performance
on every future flight.

`results.json` records training layouts, checkpoint hashes, validation
summaries, confirmation flights and final replays. After the review is
saved, `champion.json` records the winner, previous checkpoint and next
seed block (+1000). Reusing an older source repeats its seed block.
Continue from the newest completed directory even after a rejection.

## Deep flight

Use the directory of a completed failure replay or deep flight run as
the source. Install the same CPU training dependencies as for failure
replay. The command runs regression tests, training, model selection
and headless gameplay, then prints an offline report path.

```sh
python -I -B scripts/deep_flight.py --source ../dodge-reviews/dodge-EXAMPLE
```

The source champion flies as the incumbent. Three new networks start
from independent random weights. Generation one uses common expert
demonstrations from 16 layouts per pattern. In generations two and three,
each network flies its own Storm, Ambush and Barrage training layouts.
Four groups of three variants per pattern compete for inclusion. Prefer
the earliest collision or, on equal survival, the most disagreements
with the teacher. Skip layouts the teacher cannot clear. Keep the
demonstrations, label states visited by the network, and replay the last
24 labeled decisions from failures eight extra times. Each generation
adds 250 optimizer updates with balanced wait and move examples and
mirrored actions.

### Forecast and training target

For up to 26 future ticks, project visible rocks onto all 79 possible
ship positions in the 440-pixel arena. The forecast ends at the episode
limit and ignores hidden rocks and future respawns. Overlap follows the
simulator's strict bottom-point collision test. For each next position
measure time to impact, the smallest spare movement budget to reach a
clear position at each tick, and whether that budget goes negative.
Also measure distance, first impact and survival for three simple
trajectories that wait or drift in either direction toward an open lane.
These 18 values feed a 32-unit hidden layer and three action scores.
The network alone picks the highest-scoring action. The training
teacher works backward through the forecast to identify moves that
still admit a safe path, preferring a clear straight escape.

Barrage alternates a single 56–64 pixel opening around the center for
a 50-pixel ship. Its two flanks are offset by one tick. Rocks descend
14 pixels per tick. Each layout is fixed before play. Barrage is
reported separately so it cannot hide changes to the original four
patterns. It may challenge different policies to different degrees.

### Comparing generations

The first block starts at 400001 or the source's next seed, whichever
is higher. Initial demonstrations use offsets 0–15. Initialization
offsets 20, 40 and 60 each start two sets of 12 mining seeds at an
additional offset of 100 and 200. Validation uses offsets 400–415.
Require more Storm clears without a mean reward loss, preserve every
Gates and Slalom clear and allow no decrease in Ambush or Barrage clears.
Rank qualifying checkpoints first, then compare total clears, Storm
clears and summed mean rewards. Exact ties favor earlier generations
within each seed and then the lower seed across finalists.

The winning challenger must repeat the checks on offsets 500–523.
Only after deciding whether to promote it do all three finalists,
the incumbent and the 18-tick planner fly offsets 700–749. The report
replays the selected challenger and planner against the incumbent.
The training table shows each finalist's test total. The JSON also
records each finalist's results by pattern. No test score affects selection.
The three initializations share demonstrations and evaluation layouts.
Their scores describe sensitivity to training, not independent test sets.

Use the newest directory with `deep_flight.py` for the next block.
The original replay command only supports the earlier sensor network.
Keep model files and reports outside the checkout.

## Motion and endurance

Pass a completed deep flight directory with a 26-tick neural champion.
The command uses the same CPU dependencies and runs regression tests,
training, validation and all gameplay automatically. It prints the path
of a self-contained HTML report in a new directory outside the checkout.

```sh
python -I -B scripts/motion_lab.py --source ../dodge-reviews/dodge-EXAMPLE
```

Every case uses 12 rocks. Each spawn samples a vertical speed from 7
through 15 pixels per tick. The diagonal modes add 1–4 pixels per tick
to the left or right. Side-wall rebounds preserve the remaining travel
distance. The simulator still checks the rock's bottom point after each
step. Collisions and rewards use the complete scene.

| Flight | Limit | Change from the preceding flight |
| --- | ---: | --- |
| Variable | 320 | Vertical motion at individual speeds |
| Crosswind | 320 | Adds diagonal motion and wall rebounds |
| Fog | 320 | A 200 by 180 pixel region sweeps horizontally at 3 pixels per tick |
| Endurance | 960 | Continues the same obscured flight for up to 640 extra ticks |

For a given seed, all four flights share spawn draws and vertical
trajectories. Crosswind, Fog and Endurance share the same horizontal
trajectories too. A rock's center must be on screen and outside the
obscured rectangle to appear on the sensor. Visible contacts include
exact position and velocity. Hidden rocks remain in the physics engine.
The forecast uses only current contacts and always spans 26 ticks,
including near timeout. The pilots cannot see the time limit, so
Endurance exactly repeats its matching Fog flight until impact or
tick 320. These two scores are correlated.

### Deterministic and neural controls

All three pilots receive the same collision forecast for each scene.
The straight forecast keeps the original tie-breaking rule. Maximize
time to predicted impact, then minimize travel distance, then prefer
waiting, left and right in that order. The frozen network reuses the
verified deep flight weights. The motion network starts from a new
initialization and uses the same architecture and 18 features.

The first generation follows the training teacher. Two more generations
collect teacher labels along the network's own trajectories. The
teacher uses the same masked forecast. Each generation uses 20 seeds
per short pattern and adds four extra copies of the final 24 labeled
states of failed flights. Rank checkpoints by total validation clears
and then the sum of mean survival fractions across patterns. Break
exact ties in favor of the earlier generation. No pilot receives
teacher actions in validation or final testing.

With the default seed 510001, training starts at offsets 0, 100 and 200.
Validation uses offsets 300–311. The final comparison uses offsets
500–549 for all pilots. To repeat on fresh layouts, increase `--seed`
by 1000. Choose a block after the source run. The motion experiment
keeps all checkpoints and leaves the original champion unchanged.

The report shows clears and mean ticks for each pattern. Compare
survival within a pattern because flight limits differ. The replay
stores one checked asteroid track per case and separate ship positions.
Use the reveal checkbox during Fog or Endurance to inspect the hidden
rocks after scoring. This display preference cannot affect the pilots.

## Memory and tracking

Use the same completed deep flight directory as for the motion experiment.
The command runs its regression tests, trains on long flights, verifies
each checkpoint and prints a paired offline report. The original
champion stays unchanged.

```sh
python -I -B scripts/memory_lab.py --source ../dodge-reviews/dodge-EXAMPLE
```

### What the pilots know

All pilots see the same visible contacts. The stateful pilots also
receive the left edge of the visible fog rectangle. They never receive
the simulator's asteroid objects, identifiers, random seed, future
spawns or replay frames. Each flight starts with empty tracks and
fresh neural state.

The tracker advances observed positions by their measured velocities,
reflecting them at walls. It keeps a missing prediction only while
the predicted center is inside fog. An exact match on position and
velocity at reappearance keeps that rock from counting as a new threat.
Identical contacts share a track. These assumptions rely on exact
integer observations and deterministic motion in this simulator.

The recurrent model is a 32-unit gated recurrent unit (GRU). Inputs
encode the current fog position and counts of visible, tracked but
hidden, newly discovered and upper-screen contacts. For each of 79
ship positions it predicts the probability that a rock still unknown
at this tick will threaten that position 6–16 ticks ahead. Training
labels come from projecting each new sighting backward in the training
timeline to identify earlier decisions it could affect. The final
16 steps of each flight are excluded from the loss because follow-up
is incomplete. The model only reads observations in time order.

### Controls and decisions

| Pilot | Decision rule |
| --- | --- |
| Straight forecast | Original deterministic control using current observations |
| Frozen network | Verified deep flight champion using current observations |
| Tracked forecast | Same straight rule plus retained hidden contacts |
| Safe routes | Tracked contacts and a 26-tick path search |
| Reset GRU | Same route planner with learned risk and neural state cleared every tick |
| Memory GRU | Same weights and tracker with neural state carried between ticks |

The route planner first filters for positions reachable on tick 12
that still permit a safe path through tick 26. It scores these positions
by predicted exposure plus small penalties for travel and proximity
to a wall. It rewards up to six lanes of clearance on either side
from threats crossing in the first 20 ticks. This leaves room to dodge
rocks appearing late. Safe routes omits the learned exposure term. When no path
survives the known threats, all three route pilots fall back to the
tracked straight forecast. With no fog, the neural risk term is off.

### Evaluation

The default block starts at seed 610001. Generate 48 Endurance flights
using Safe routes and train for six epochs in ordered 48-tick windows.
Carry hidden state across windows of the same flight and exclude padding
from the loss. Evaluate epochs 2, 4 and 6 on 12 Endurance flights at
offsets 100–111. Select by clears, then mean ticks, then earlier epoch.
At offsets 500–549 all six pilots fly each of the four motion patterns.
The Fog and Endurance cases share their first 320 ticks. Increase
`--seed` by 1000 for a new block.

The report also measures mean squared probability error (Brier score)
for the two GRU modes on the same held-out Safe routes observations.
Lower is better. The score averages over lanes and time, so nearby
measurements are correlated. Compare Memory GRU with Reset GRU for
the effect of remembering history, and with Safe routes for the effect
of adding learned risk to the planner.

## Adaptive risk and extended survival

Use two completed memory runs with different initialization seeds,
distinct checkpoints and disjoint test layouts. Keep each run's
`results.json` and verified checkpoint together. For example, generate
the two source directories using the memory command with seeds 620001
and 621001. Substitute their paths below.

```sh
python -I -B scripts/adaptive_lab.py --sources ../dodge-reviews/dodge-A ../dodge-reviews/dodge-B
```

The command runs its tests and all flights headlessly. It copies and
checks the two frozen GRU checkpoints, tunes risk weighting and saves
an offline report outside the checkout. Use trusted local sources.
Keep the two original directories to reproduce the tuning pass.

### What changes each tick

| Pilot | Decision rule |
| --- | --- |
| Straight forecast | Original deterministic benchmark using visible contacts |
| Safe routes | Tracked rocks, 26-tick search and clearance preference |
| Full risk | Safe routes with the mean predicted lane risk at full weight |
| Adaptive risk | Same planner with a bounded weight recalculated each tick |

The GRUs and tracker receive a shared stream of visible contacts and fog
positions. Each pilot controls a separate ship. The simulator checks
that their observations match. Only inspection and scoring use hidden
positions. The planner still filters for reachable destinations with
a safe continuation whenever one exists.

Across lanes within 12 steps of the ship, measure the range of mean
risk and the mean absolute difference between the two models. A spread
of at most 0.01 disables the learned term. Otherwise the confidence
factor is the spread divided by the spread plus 0.04 plus twice the
disagreement. This is a heuristic. Multiply confidence by the chosen
gain and cap it so the cost difference between lanes due to learned
risk cannot exceed the chosen cap. Finally scale by the fraction of
13 possible positions reachable after six ticks of known threats.

### Replay and selection

1. Rebuild each source Safe routes flight from its seed. Restore the
   tracker and both neural states by running the original opening.
   Check the entire baseline trajectory and score against the record.
2. Starting 48 decisions before collision or timeout, try nine gain
   and cap pairs. Continue each branch until collision or tick 960.
   A rescue requires clearing the flight. Penalize each lost original
   clear twice as much as a rescue earns. Break ties by mean survival.
3. Run the best three settings from tick zero on 24 separate layouts.
   Select by the sum of clears at 960 and 1,920 ticks, then mean survival
   through 1,920, then replay rank. Test scores cannot affect selection.
4. Compare the selected challenger against all controls on 50 new
   layouts. The default validation block begins at 710001 and testing
   begins 100 seeds later. Use `--size` from 1 to 100 and increase
   `--seed` by 1000 for a fresh block.

The original 100 Endurance flights are now development data. New
flights run until impact or tick 7,680. Count clears at 960, 1,920,
3,840 and 7,680 on the same paths. An impact on the milestone tick
is a loss. Average survival at each milestone is capped at that tick.
The milestones are correlated. The tables distinguish checkpoint
survival from finishing the entire challenge.

To keep long replays small, the report stores ship positions, initial
rock velocities and respawn events. Its viewer reconstructs reflected
paths locally. The source champions remain unchanged.

## GPU training and emergency decisions

The memory and escape labs accept `--device auto` (default), `cpu` or
`cuda`. For an NVIDIA run use a CUDA-enabled PyTorch environment and
request CUDA explicitly. A CPU-only installation then fails before
training. Auto uses CUDA when available and reports the chosen device.
Each training measurement checks for finite, changed parameters on
that device. CUDA timings include synchronization and report peak
allocated tensor bytes. They exclude data collection and gameplay.
Tiny networks can spend more time launching kernels than computing.

Run `python -I -B scripts/benchmark_training.py` to verify a CUDA
environment before a longer campaign. The benchmark collects 48
headless training flights once. With the same initialization and
inputs, it runs GPU, CPU, CPU and GPU in that order, three epochs
each. JSON output reports every epoch and the median of the four
warm measurements per device. It requires exact repeatability within
each device and measures the largest parameter difference across them.
The test times the recurrent optimizer workload separately from
startup, simulation and inference. Compare timings under similar load.

The headless simulator, observation tracker, deterministic benchmarks
and online decisions run on CPU. Checkpoints are portable CPU tensors.
Keep the training environment and device fixed for reproduction.
Deterministic algorithms do not guarantee identical floating-point
results across different hardware or software versions.

Use a trusted schema 9 adaptive run with its two verified GRU files.
The following command runs automated checks, replay, training,
validation, new paired flights and offline report generation.

```sh
python -I -B scripts/escape_lab.py --source ../dodge-reviews/dodge-A --device cuda
```

Use `--output` for an external parent directory. To resume, repeat
the command with `--resume` pointing to the printed run directory.
Keep inputs, code, device, mode and seed unchanged. Cache digests
detect accidental damage. Use only trusted local run directories.

| Mode | Initializations | Validation layouts | New paired layouts |
| --- | ---: | ---: | ---: |
| smoke | 3 | 12 | 12 |
| development | 5 | 100 | 100 |
| comparison | 5 | 100 | 500 |
| qualification | 5 | 100 | 2,000 |

Select with `--mode`. Validation begins at `--seed` (default 820001).
Test seeds start 1,000 later. Reserve a fresh block of 3,000 seeds
per experiment. Repeating a block is a reproduction run.

### What the selector learns

1. Rebuild every recorded Safe routes trajectory. Compare the original
   positions and impact time. Fork Safe routes, adaptive risk and the
   emergency controller at 8, 16, 32, 48, 96, 192 and 384 ticks from
   the end when available, plus the whole flight. Each replay cache
   records all three survival lengths in that order, excluding an
   impact tick. Follow-up ends at most 96 ticks beyond the recorded
   flight, capped at 7,680.
2. Sample disagreements every three ticks during the final 96 decisions.
   Train a small network to predict each alternative's gain over Safe
   routes as a fraction of 96 ticks. Each training branch follows one
   expert for up to 96 ticks. At evaluation the selector can reconsider
   every tick. An estimated gain must exceed 0.05 to switch.
3. For each first action count the safe steps reachable through the
   known 26-tick forecast. Prefer longer paths. The emergency pilot
   breaks ties by the sum of reachable lane counts over eight ticks,
   then by the planner's choice. The selector refuses actions that
   shorten known survival even if the forecast has no complete path.
4. Choose among independent neural starts by validation clears at
   1,920 ticks, then average ticks. Freeze before the fresh comparison.
   Retain the original planner and every candidate. The bootstrap
   resamples whole layouts 2,000 times for the mean paired difference
   at 15,360 ticks. A smoke run only checks the workflow.

### How to read a crash

The replay picker shows the shortest first-sighting warning among
colliding rocks and flags impacts within two lanes of a wall. A
separate backward search uses actual post-step rock positions to
find the latest point when a different path could survive through
the impact tick. A missing path means even complete hindsight could
not avoid an impact by that time from the original start. A path
does not prove the pilot had enough information to follow it.
Neither the search nor the hidden positions enter the policy input.

## Endurance qualification

Use a CUDA PyTorch environment and a Rust compiler with its native linker.
The Rust program uses only the standard library. Start with a trusted
adaptive run (schema 9) and a completed escape pilot from that same
run (schema 10) that includes at least one short-warning collision.

```sh
python -I -B scripts/endurance_champion.py --source ../dodge-reviews/dodge-A --previous ../dodge-reviews/dodge-B --seed 910001
```

All gameplay is automated. Keep the printed run directory private.
Use `--output` for a different external parent. A new experiment needs
a fresh block of 6,000 seeds. Reusing seeds repeats an experiment.

| Offset from the seed | Layouts | Use |
| --- | ---: | --- |
| 0 | 512 | Safe routes training trajectories |
| 1,000 | 100 | Choose one of five initializations by mean survival |
| 2,000 | 100 | First independent comparison |
| 3,000 | 500 | Second independent comparison |
| 4,000 | 2,000 | Final qualification and promotion decision |

The pilot's earlier failures are now training data. Replay follows each
recorded path through impact and checks the warning time. Fresh training
flights use up to 1,952 decisions and reserve 96 more frames for labeling.
Sample every decision in the final 96 ticks of crashes with at most eight
ticks of warning, every third decision there for other crashes, and every
twelfth decision elsewhere. Only disagreements produce samples. Score
each expert over the next 96 steps from the same position. The label is
the difference in safe steps relative to Safe routes divided by 96.

Five independently seeded networks share the examples. Batched matrix
operations keep their weights and optimizer state separate. Training uses
100 full-batch Adam updates. Timings and peak GPU memory in the candidate
records cover the shared training operation and should not be added.

Python supplies the original random draws. The Rust evaluator streams
up to 32 layouts at once in blocks of 512 ticks. The two forward GRUs
carry separate state for each active layout across block boundaries.
Only visible contacts and inferred tracks inform the forecast. The
engine uses actual asteroid positions for scoring. It checks the planner
against saved paths and both policies against Python before evaluation.
Floating-point differences between implementations can change close
decisions. Use a fixed environment and batch size for reproduction.

### Choosing a champion

The first two cohorts are descriptive. Never retune between cohorts.
Only the final 2,000 paired layouts determine eligibility. Resample
whole layout pairs 10,000 times for a two-sided 95% percentile interval
on the mean change in survival through 15,360 ticks. The interval must
lie above zero and the observed mean must improve by more than 5%.
Require at least as many clears at each of 960, 1,920, 3,840, 7,680
and 15,360 ticks and no increase in short-warning impacts. These last
checks are safeguards, not separate claims of statistical significance.

The runner keeps all five weight files, individual paired outcomes and
`qualification.json`. It reloads the frozen checkpoints, replays validation
and all three comparisons, and verifies the decision. The resulting
`endurance-champion` directory includes a manifest and the required
weights. On a failed gate its policy stays Safe routes. Earlier runs,
the deterministic benchmark and game defaults remain unchanged.
Load a verified directory with `scripts.endurance_champion.load(path)`
to obtain the models and policy for `scripts.adaptive_lab.fly`.

For interrupted qualification, repeat the same source, previous run and
seed arguments with `scripts/qualify.py --resume RUN`. For verification
alone use `scripts/endurance_champion.py --source SOURCE --run RUN`.
Keep the original code, software versions, device and inputs together.

## Predictive escape

Start with the promoted selector from the original 2,000-layout qualification
and its matching schema 10 flight history. Keep the selector in its original
run directory beside the qualification report. The runner needs Rust and
the CUDA environment used for Endurance qualification.

```sh
python -I -B scripts/predictive_lab.py --champion RUN/endurance-champion --previous ESCAPE --seed 950001
```

The command trains, plays, scores and replays the experiment without a
window. Keep the printed output directory private. Add `--resume DIRECTORY`
to continue a run with the same inputs, software and device. Use a separate
output directory for a new experiment. Changing the seed changes the attacks,
validation and evaluation cohorts. The forecast training data and the
historical failures stay fixed. Reserve a fresh block of 20,000 seeds per
independent run.

### What the pilot sees

The tracker supplies only measured positions, velocities and projections of
previously seen rocks. A 64-unit forward GRU estimates the probability that
a rock unseen at the decision time will cross each lane 6 to 16 ticks later.
Training uses 256 background sequences starting at seed 940001, with 512
labeled frames each. A further 16 frames provide follow-up observations.
Labels come from later first sightings. Alternate epochs reflect the sensors
and labels horizontally. The two original GRUs continue feeding the frozen
selector. Predictions never change the obstacle stream.

For each decision the planner finds the longest reachable path through
26 ticks of known motion. It intersects reachable lanes at a target time
with lanes that still have a viable continuation. It scores the remaining
lanes by predicted exposure, distance, wall proximity and clearance from
crossings near arrival. It traces back a safe first step and replans after
each observation. The six settings in each profile give the target tick,
exposure multiplier, clearance limit in lanes, window radius in ticks,
edge cost and maximum exposure cost. One lane of clearance offsets 100
cost units. Exposure is the rounded probability times the multiplier
times 100, capped at the specified maximum.

### Development and evaluation

The historical pilot and incumbent collided at the same time with at most
eight ticks of warning on seeds 821008 through 821012. The ten profiles
come from development sweeps. Only profiles that fly beyond all five
impact times are eligible. These cases measure regression on known examples.
They are excluded from the independent comparison.

| Offset | Layouts | Purpose |
| --- | ---: | --- |
| 0 and 100 | 40 per family | Fit two generators against the frozen incumbent |
| 1,000 | 512 | Select and freeze one eligible strategy |
| 2,000 and 2,256 | 128 per family | Compare initial and trained attacks with matched seeds |
| 3,000 | 96 | Measure forecast error under sustained fog |
| 10,000 | 10,000 | Compare Safe routes, the incumbent and the frozen challenger |

Pincer draws inward-moving groups. Veil biases a band of rocks toward
the moving fog. Each generator searches five parameters for five rounds.
Each round evaluates 12 distributions on eight common seeds, then fits
the next distribution to the best three. Pincer minimizes the incumbent's
mean survival through 1,024 ticks. Veil also rewards short-warning impacts.
The generator cannot see the pilot during play. These altered layouts
measure weaknesses separately from ordinary survival.

On validation, prefer settings with no more short-warning crashes than
the incumbent. Maximize mean survival within that set, falling back to
all eligible settings if necessary. Freeze before testing. Forecast
quality uses mean squared probability error on all lane observations
and on the subset where the lane center has remained beneath the upper
fog for 32 consecutive ticks or more. Lane observations within a
layout are correlated.

### Qualification and replay

The primary comparison uses 10,000 paired layouts under the original
Endurance rules. Its two-sided 95% interval resamples **whole layout
pairs** 10,000 times. Promotion requires a positive lower bound, more than
5% mean improvement, no loss at any survival milestone and no increase in
short-warning crashes against the incumbent. A collision on a milestone
tick misses the milestone. Safe routes remains a separate control.

The runner reloads the weights, reproduces validation and qualification
and compares the path digest, warning time and outcome for every pilot.
If the challenger completes a flight, the first successful action sequence
also runs against the original Python physics. The run keeps the private
checkpoint, batch records, frozen settings, generator histories and
`qualification.json`. A successful flight adds `first-clear.json`.
Promotion adds a separate `endurance-champion` directory. Load that
directory with `scripts.endurance_champion.load` for Python flights.
The previous bundle and game defaults are preserved.

### First predictive comparison

The original seed 950001 run used revision `035f819b`. Use that revision
to resume its private records. The code fingerprint includes the runner.
Seeds 960001 through 970000 are now a used test cohort.

| Measure | Safe routes | Incumbent selector | Predictive escape |
| --- | ---: | ---: | ---: |
| Mean ticks | 1,542.53 | 1,677.12 | 1,870.46 |
| Survived 960 | 5,317 | 5,633 | 5,936 |
| Survived 1,920 | 2,875 | 3,212 | 3,580 |
| Survived 3,840 | 848 | 1,007 | 1,306 |
| Survived 7,680 | 79 | 97 | 149 |
| Survived 15,360 | 1 | 1 | 3 |
| Short-warning collisions | 6,264 | 5,675 | 5,897 |

The 95% paired interval for the mean gain over the selector was 151.39
to 234.71 ticks. The challenger survived longer on 4,063 layouts, less
on 3,427 and tied on 2,510. It escaped all five targeted impacts but
crashed later on those flights and earlier on the other three historical
cases. It also averaged 455 ticks against Veil compared with 503 for the
selector. The selector retained the title because short-warning collisions
increased by 222. These results describe a simulator experiment.

## Hybrid Endurance

Use the original selector bundle (`CHAMPION`), the matching schema 10
pilot directory (`ESCAPE`) and the completed predictive run (`PREDICTIVE`).
The predictive run supplies its trained forecast and two frozen attack
distributions even though it failed promotion. Keep these directories
outside the checkout. The runner requires Rust and CUDA PyTorch.

```sh
python -I -B scripts/hybrid_lab.py --champion CHAMPION --previous ESCAPE --source PREDICTIVE --seed 1200001
```

Use `--output PARENT` to choose the private results directory. To resume,
repeat the command with `--resume RUN` using the same inputs, code, device
and software versions. Reusing the seed reproduces the comparison. Reserve
a disjoint block of 125,000 seeds for each future independent comparison.

### Learning from fog emergence

The GRU starts from the predictive weights. It receives the original
14 sensor features and estimates which lanes a new rock could cross in
the next 20 ticks with at most eight ticks between first sight and impact.
The label uses the first visible position and velocity. A crossing can
label only decisions made before that sighting. The training sequences
include 20 extra observation frames to finish labeling the last decisions.

Training starts at seed 1100001. Every third sequence comes from the
previously trained Veil generator. There are 256 ordinary and 128 Veil
sequences of 512 labeled steps. Training runs 24 epochs on the GPU, with
horizontal reflection on alternate epochs. Both the incumbent selector
and its two original GRUs stay frozen.

### Switching strategies

At each decision, measure the difference between the highest and lowest
forecast probabilities within one target horizon of the ship, clipped to
the arena. Below the switching threshold the incumbent chooses from its
current lane. Otherwise the forecast steers the predictive planner. Both
experts retain their observation histories through handoffs. The threshold
after `@` in a profile is measured in basis points, so `@1600` requires a
spread of 0.16 to activate predictive escape. The native evaluator records
the number of decisions delegated to the incumbent separately from the
lane sequence.

| Offset from the seed | Layouts | Tick cap | Purpose |
| --- | ---: | ---: | --- |
| 0 | 1,024 | 30,720 | Ordinary validation |
| 2,000 | 512 | 2,048 | Veil validation |
| 4,000 | 1,024 | 2,048 | Independent Veil challenge |
| 6,000 | 1,024 | 2,048 | Independent Pincer challenge |
| 100,000 | 25,000 | 30,720 | Independent qualification |

Of eight profiles, prefer those with fewer short-warning crashes than
the incumbent on ordinary validation and no increase on Veil validation.
If none passes both checks, prefer those that pass the ordinary check
alone. If that set is empty, rank all eight. Within the eligible set,
maximize the sum of the ratios of mean survival to incumbent mean
survival in each suite. Resolve ties by profile order. Freeze the chosen
profile and checkpoint before opening the qualification layouts.

### Scoring and replay

Only the 25,000 ordinary paired layouts can change the champion. Compare
against the incumbent selector. Safe routes remains a fixed control.
Bootstrap the paired difference in survival through 30,720 ticks by
resampling whole layouts 10,000 times. The 95% interval must be positive,
the mean gain must exceed 5%, and the challenger must maintain every
milestone count through 30,720 without increasing short-warning crashes.
A collision on the last tick still fails that milestone.

The two workers evaluate independent groups of at most 64 layouts. After
reloading the checkpoints, the runner checks every validation and
qualification result, including lane digests and delegation counts. It
also checks every qualification flight that passed 15,360 ticks in the
original Python simulator. The private run contains `qualification.json`,
`long-flights.json`, the checkpoint, settings and batch records. A passing
hybrid receives a new self-contained schema 3 bundle compatible with
`scripts.endurance_champion.load` and `scripts.adaptive_lab.fly`. The
predecessor and default game settings stay unchanged.

### First hybrid comparison

The hybrid passed all four checks and was promoted locally. Scoring
used `8f8fcd04` and the resumed verification used `0f41989e` with the
same simulator and model code. The seed block 1200001 through 1325000
has been used. Reserve a new block for future selection and qualification.
Validation froze the profile
`16,20,10,10,45,2000@1600` before the first independent layout.
The incumbent handled 32.79% of hybrid decisions. Both strategies
contributed on every ordinary test flight.

| Measure on seeds 1300001 through 1325000 | Safe routes | Incumbent selector | Hybrid |
| --- | ---: | ---: | ---: |
| Mean ticks | 1,550.88 | 1,686.98 | 1,882.45 |
| Survived 960 | 13,428 | 14,120 | 15,117 |
| Survived 1,920 | 7,233 | 7,962 | 9,048 |
| Survived 3,840 | 2,062 | 2,554 | 3,187 |
| Survived 7,680 | 181 | 274 | 387 |
| Survived 15,360 | 0 | 3 | 11 |
| Survived 30,720 | 0 | 0 | 0 |
| Short-warning collisions | 15,876 | 14,471 | 13,588 |

The hybrid gained 195.47 mean ticks (+11.59%). The 95% paired bootstrap
interval was +166.91 to +224.22 ticks. The hybrid lasted longer on 11,021
layouts, less on 9,252 and the same on 4,727. Its longest flight ended
on tick 23,414 at seed 1302349. All three pilots eventually crashed on
every ordinary test layout.

The incidence of short-warning crashes declined by 3.532 percentage
points (6.10% relative). On 5,539 pairs only the incumbent
had a short-warning crash. On 4,656 only the hybrid did. The two-sided
exact paired test gives p = 2.32 × 10⁻¹⁸ for that secondary outcome.

| Independent challenge | Selector mean | Hybrid mean | Selector short warnings | Hybrid short warnings |
| --- | ---: | ---: | ---: | ---: |
| Veil | 717.46 | 768.54 | 689 | 636 |
| Pincer | 864.63 | 1,039.22 | 610 | 520 |

Each family used 1,024 paired layouts and a 2,048-tick cap. These
comparisons describe the complete pilot. An additional exploratory
comparison with switching disabled used separate seeds starting at
1210001 (Veil), 1212001 (ordinary) and 1214001 (Pincer). On those
1,024 pairs per family, all three paired 95% intervals for the effect
of switching on mean survival included zero. The main comparison alone
cannot separate the effect of the new training from strategy selection.

### Hybrid replay and known failures

After reloading the checkpoints, all 1,536 validation layouts and 25,000
qualification layouts reproduced in the batched CUDA and Rust evaluator.
The original Python simulator confirmed all 238,408 ticks across the
14 recorded long flights (11 hybrid and three selector). The exported
bundle retained the previous selector and both risk networks unchanged.
The offline review verified the manifest, four weight files and recorded
trajectories.

Reloading the exported hybrid in the same batched evaluator reproduced
all 2,688 routes in the 14 batches containing long flights (896 layouts
with three pilots). Running the hybrid one decision at a time on the CPU
gave the same impact tick on all 11 long hybrid flights. Ten routes
matched exactly. On seed 1302349 at tick 3,522, rounding a forecast cost
put the CPU ship in lane 10 and the GPU ship in lane 11. They rejoined
on the next tick. Feeding the original CUDA forecasts to the Python
planner reproduced the entire route. Use the recorded paths for exact
playback. This small comparison does not establish identical behavior
across inference devices.

The five historical cases used to develop predictive escape are separate
from these test layouts. These flights start at tick zero. The hybrid
outlasted three of the original impacts, tied one and crashed earlier on
one. None of the five flights reached the time limit.

| Historical seed | Incumbent ticks | Hybrid ticks | Difference |
| --- | ---: | ---: | ---: |
| 821008 | 1,480 | 2,360 | +880 |
| 821009 | 378 | 1,550 | +1,172 |
| 821010 | 200 | 200 | 0 |
| 821011 | 744 | 1,370 | +626 |
| 821012 | 3,953 | 2,093 | −1,860 |

### Offline flight review

Use the completed private run directory. The review runs with the
Python standard library and never loads a model into a neural network.

```sh
python -I -B -S tests/test_endurance_review.py
python -I -B -S scripts/reviews/endurance.py --run RUN
```

Open the printed `Hybrid-Endurance.html` file locally. Move the first
slider to read the three survival counts at 60-tick intervals. Select any
flight that passed 15,360 ticks, seek to the last 60 ticks, or reveal
hidden rocks. That switch only changes playback. The dotted box shows
the strict boundaries used for asteroid centers in the collision test.

The reader checks the frozen choice, replay counts, batch checksums and
seed order. It recounts means, short warnings, milestones, paired outcomes
and handoffs. It verifies the trajectory hashes and reconstructs each
long flight from its seed to check movement and impact timing. A promotion
also requires the matching local manifest and four weight files. The
confidence interval and stress summaries come from the runner. Repeating
the neural evaluation still requires the original campaign environment.
Generated reviews belong beside the private evidence, outside this repository.

## Relay Endurance

Use the promoted Hybrid bundle from the previous experiment. The runner
checks its qualification, gates, replay counts and weight digests before
using it as the incumbent. Use the CUDA Python environment and Rust
compiler from Hybrid Endurance. Keep the private run and its parent
qualification together.

```sh
python -I -B -u scripts/relay_lab.py --champion HYBRID_RUN/endurance-champion --output PRIVATE_PARENT
python -I -B -S scripts/reviews/endurance.py --run RELAY_RUN
```

The first command prints a new directory. To recover an interrupted run
add `--resume RELAY_RUN` with the same inputs and seed. The second command
writes `Relay-Endurance.html` beside the completed report. The reader
checks the frozen training and attack records and recounts the mean,
short warnings and crashes in each stress panel. It verifies five weight
files if the challenger earned a local export.

### Training and control

1. Fit Veil and Pincer separately against the complete Hybrid. Each of
   five rounds evaluates 12 spawn distributions on eight shared layouts.
   The Veil objective rewards short-warning impacts as well as early
   crashes. Neither generator gets access to the ship's actions.
2. Initialize a second recurrent forecast from Hybrid. Train for 32
   epochs on 512 ordinary and 256 Veil sequences of 512 frames each.
   The training labels use future contacts. Both pilots see only the
   observation history available at the time of their decision.
3. Compare eight fixed profiles on 1,024 ordinary and 512 Veil validation
   layouts. Prefer fewer ordinary short warnings and no increase on Veil.
   Within that set maximize the sum of mean survival ratios relative to
   Hybrid. If no profile meets both criteria, try the ordinary criterion
   alone, then all profiles. Freeze the winner before qualification.
4. Update both forecasts every tick. When the new forecast's local risk
   spread reaches its threshold, use its predictive planner. Otherwise
   ask Hybrid to act from Relay's current lane. Hybrid can in turn use
   its original selector. The independent baseline flies its own route.

### Independent test

The default training blocks start at 1400001 (Veil), 1400101 (Pincer)
and 1401001 (forecast). Ordinary and Veil validation begin at 1500001
and 1502001. Held-out attacks start at 1504001 and 1506001, with 1,024
layouts per family and a 2,048-tick cap. Historical failures and attack
tests stay separate from the promotion decision.

The paired comparison uses 25,000 ordinary layouts beginning 100,000
seeds after the validation start. The cap is 30,720 ticks. The report
retains the historical column keys `safe`, `incumbent` and `hybrid` for
Safe routes, Hybrid and Relay respectively. The runner reloads the
models, repeats all panels, checks the route digests and replays every
15,360-tick survivor in the original Python simulator.

Promotion requires a positive lower bound on the paired 95% bootstrap
interval, a mean gain above 5%, at least as many survivors at every
milestone and no increase in crashes with eight or fewer ticks of
warning. A winning bundle includes both forecasts and the original
selector and risk models. The old bundle stays intact.

The default test seeds 1600001 through 1625000 are now used.
To test a future challenger, reserve a disjoint block with `--seed`
and record the choice before evaluation. Repeating this run checks
reproducibility only.

### Relay results on the fresh test block

**Hybrid retained.** Relay reduced short-warning crashes by 764 and
averaged 14.81 more ticks (+0.78%). The 95% paired interval from 10,000
bootstrap samples ran from -11.34 to +40.39 ticks. The gain fell below
5% and 27 fewer flights cleared 7,680 ticks. Only the short-warning check
passed. None of the three pilots survived the full challenge.

| Measure on seeds 1600001 through 1625000 | Safe routes | Hybrid | Relay |
| --- | ---: | ---: | ---: |
| Mean ticks | 1,561.60 | 1,896.25 | 1,911.06 |
| Survived 960 | 13,470 | 15,179 | 15,307 |
| Survived 1,920 | 7,327 | 8,999 | 9,205 |
| Survived 3,840 | 2,102 | 3,281 | 3,303 |
| Survived 7,680 | 201 | 425 | 398 |
| Survived 15,360 | 1 | 6 | 7 |
| Survived 30,720 | 0 | 0 | 0 |
| Short-warning collisions | 15,608 | 13,464 | 12,700 |

Relay lasted longer on 8,013 layouts, shorter on 7,957 and tied on
9,030. Its longest flight ended on tick 17,911 at seed 1623797. Hybrid
reached tick 21,382. Short-warning crashes fell from 53.856% to 50.800%
of layouts, a 5.67% relative reduction. Only Hybrid had such a crash on
4,436 pairs and only Relay did on 3,672. The two-sided exact paired test
gives p = 2.26e-17 for this secondary outcome. All 25,000 Relay flights
eventually crashed.

The RTX 3060 trained on 393,216 labeled frames including 131,072 Veil
frames. A second run reproduced both generator histories and all learned
tensors. Validation selected `16,24,11,11,45,3000@700` from eight profiles.
A spread of seven percentage points within 16 lanes activates predictive
escape. Hybrid handled 4,862,942 of 47,776,443 decisions (10.18%). Both
strategies contributed on all 25,000 flights.

| Attack | Hybrid mean | Relay mean | Paired 95% interval for change | Hybrid short warnings | Relay short warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Veil | 758.04 | 825.36 | +24.27 to +110.27 | 680 | 634 |
| Pincer | 980.80 | 1,090.11 | +59.55 to +159.54 | 562 | 486 |

### What changed when switching or training was disabled

An exploratory comparison kept the frozen planner settings and used
1,024 additional pairs per panel. To measure switching, run the new
forecast alone by removing the `@700` suffix and omitting the incumbent
argument. To measure retraining, keep switching and use the original
Hybrid forecast for both inputs. Each cell below gives the change in
mean ticks for the complete Relay pilot relative to that control,
with a paired 95% bootstrap interval.

| Panel and first seed | With switching | With retraining |
| --- | ---: | ---: |
| Ordinary 1510001 | -7.12 (-48.72 to +33.82) | -110.06 (-216.52 to -0.48) |
| Veil 1512001 | -3.43 (-20.84 to +13.79) | +39.65 (+10.56 to +68.38) |
| Pincer 1514001 | +20.67 (+1.67 to +39.56) | +32.75 (-0.13 to +65.50) |

These exploratory comparisons suggest a cost to applying the retrained
forecast on ordinary flights. The intervals have no adjustment for
multiple comparisons. The control pilots were never eligible for promotion.

## Horizon Endurance

Horizon starts from the **promoted Hybrid**. Relay remains an experimental
comparison. The campaign repeats the Veil and Pincer searches and trains
the specialist on the same mix of 512 ordinary and 256 Veil sequences.
Use the CUDA environment, compiler and private Hybrid bundle described
above.

```sh
python -I -B -u scripts/relay_lab.py --horizon --champion HYBRID_RUN/endurance-champion --output PRIVATE_PARENT
python -I -B -S scripts/reviews/endurance.py --run HORIZON_RUN
```

Use the printed directory for `HORIZON_RUN`. To recover an interrupted
campaign, add `--resume HORIZON_RUN` to the original command and use the
same source, device and settings. The offline reader writes
`Horizon-Endurance.html`. It recounts paired short warnings, checks
attack totals and compares the five historical flights with the records
frozen at validation. A successful promotion writes a separate schema 5
bundle with both forecasts and the original selector and risk models.

### How Horizon chooses an escape

A rock first seen at height zero can remain in the collision zone
through tick 42 at the minimum speed of seven pixels per tick. Horizon
projects current tracks through that last possible crossing, including
reflections. It retains observed tracks when they enter the mask. It
has no access to unobserved spawns or future sensor readings. The
baseline continues to use its original 26-tick window.

The planner finds the furthest reachable tick and eliminates goals
that cannot survive that far. It scores nearby destinations using
predicted risk, distance moved, wall proximity and free space. It
checks the space around arrival both over the whole window and in
three consecutive parts. This distinguishes a brief crossing from
a lane repeatedly blocked by visible hazards.

Both recurrent models update on each tick. The ordinary forecast
guides the ship unless its center lies inside the horizontal span of
the fog or within 30 pixels of either edge and ordinary risk in that
lane reaches the threshold. Then the fog specialist guides the same
planner. In the strategy string `H...@threshold/H...`, each six-number
profile sets the goal depth, risk weight, clearance limit, half-window,
wall weight and weight for the three clearance measurements. The
threshold is in basis points. For Horizon, the stored `incumbent_steps`
counts uses of the ordinary forecast. The Hybrid control flies its own
route throughout.

### Selection and evaluation

The five persistent failures were used to search for candidate settings.
Ten profiles went forward to validation. Selection prefers profiles with
no additional short warnings on ordinary layouts, then preservation of
the 7,680-tick count, then no additional Veil short warnings. If a
filter would leave no candidates, selection falls back to the last
nonempty set. Within the chosen set, the score is the ordinary mean
relative to Hybrid plus one tenth of the corresponding Veil ratio.

| Panel | First seed | Layouts | Tick cap |
| --- | ---: | ---: | ---: |
| Ordinary validation | 1800001 | 3,072 | 30,720 |
| Veil validation | 1808001 | 1,024 | 2,048 |
| Veil stress | 1804001 | 1,024 | 2,048 |
| Pincer stress | 1806001 | 1,024 | 2,048 |
| Independent qualification | 1900001 | 50,000 | 30,720 |

Only the final ordinary panel determines promotion. The runner requires
a positive lower bound on the paired 95% bootstrap interval, greater
than 5% mean improvement, no milestone losses and no increase in
short-warning collisions. A collision on the milestone tick misses that
milestone. Historical layouts, attack panels and other diagnostics
cannot offset a failed requirement. The default qualification block
through 1950000 is now used. Reserve a disjoint block with `--seed`
before evaluating a future challenger.

### Frozen choice

Validation selected `H16,52,12,11,100,28@2700/H16,63,12,11,100,28`.
The candidate used the specialist at 27% predicted lane risk near fog.
On ordinary validation it raised mean survival from 1,843.70 to
1,979.84 ticks, with 54 versus 53 survivors at 7,680 ticks. Short
warnings rose from 1,650 to 1,715. All ten candidates had more ordinary
short warnings, so the fallback ranking applied. On Veil validation,
mean survival rose from 756.55 to 775.31 ticks and short warnings
fell from 684 to 670.

The qualification used the [frozen campaign source](https://github.com/nobodyproduction5885/ml-rl-asteroid-dodger/commit/d879be9c8cd348d427a35efbd891e4e8083ccf67).
A subsequent change makes the registry reject incomplete unsuccessful
reports before reading their settings. It leaves scoring, model weights
and promotion criteria unchanged. Use the frozen source to reproduce
the original run fingerprint.

### Independent Horizon results

**Hybrid retained.** Horizon averaged 57.51 more ticks (+3.03%).
The paired 95% bootstrap interval from 10,000 resamples was +37.01
to +77.78 ticks. Mean survival improved and every milestone count
held or increased. The gain fell short of 5% and Horizon had 1,455
more short-warning impacts. Both failures block promotion.

| Measure on seeds 1900001 through 1950000 | Safe routes | Hybrid | Horizon |
| --- | ---: | ---: | ---: |
| Mean ticks | 1,554.26 | 1,900.82 | 1,958.32 |
| Survived 960 | 26,981 | 30,296 | 30,827 |
| Survived 1,920 | 14,483 | 18,202 | 18,744 |
| Survived 3,840 | 4,262 | 6,629 | 7,018 |
| Survived 7,680 | 344 | 822 | 931 |
| Survived 15,360 | 2 | 15 | 17 |
| Survived 30,720 | 0 | 0 | 0 |
| Short-warning collisions | 31,343 | 26,944 | 28,399 |

Horizon lasted longer on 18,806 layouts and less on 18,094, with 13,100
ties. The fog specialist guided 14.15% of its decisions. Horizon reached
tick 22,400 on seed 1914618. The longest Hybrid flight reached 20,918.
All three pilots eventually crashed on every layout. The 7,680-tick
count increased by 109 (13.26%). The 15,360-tick counts are small.

### Short-warning analysis

Hybrid alone had a short-warning impact on 8,429 pairs and Horizon
alone on 9,884. The two-sided exact paired test for this secondary
outcome gives p = 5.92e-27. The increase was 2.91 percentage points
of layouts, or 5.40% relative to Hybrid. A short warning means one
through eight ticks from first sighting to impact.

| Impact tick | Hybrid | Horizon | Difference | Hybrid per 100,000 ticks | Horizon per 100,000 ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 to 960 | 10,737 | 10,925 | +188 | 28.32 | 28.57 |
| 961 to 1,920 | 6,471 | 6,879 | +408 | 28.40 | 29.37 |
| 1,921 to 3,840 | 6,245 | 6,614 | +369 | 28.51 | 28.95 |
| 3,841 to 7,680 | 3,037 | 3,473 | +436 | 27.99 | 29.64 |
| 7,681 to 15,360 | 446 | 499 | +53 | 28.58 | 30.02 |
| 15,361 to 30,720 | 8 | 9 | +1 | 37.38 | 22.79 |
| All ticks | 26,944 | 28,399 | +1,455 | 28.35 | 29.00 |

The rates divide impacts by each pilot's time in the range, including
the collision tick. They help describe the effect of flying longer.
The surviving layouts differ across pilots, especially in the last
range. Use the paired layout comparison for the promotion decision.

### Historical failures and attacks

| Historical seed | Hybrid ticks | Horizon ticks | Later by |
| --- | ---: | ---: | ---: |
| 821008 | 2,360 | 2,650 | 290 |
| 821009 | 1,550 | 2,587 | 1,037 |
| 821010 | 200 | 4,185 | 3,985 |
| 821011 | 1,370 | 1,665 | 295 |
| 821012 | 2,093 | 4,131 | 2,038 |

Each flight started at tick zero and eventually crashed. The Python
CPU pilot reproduced the batched CUDA and Rust paths exactly on all
five. These cases helped develop the planner and cannot establish
generalization to other layouts.

| Independent attack | Hybrid mean | Horizon mean | Paired 95% interval for change | Hybrid short warnings | Horizon short warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Veil | 746.03 | 779.97 | -11.97 to +79.80 | 694 | 694 |
| Pincer | 947.15 | 936.21 | -64.69 to +43.14 | 571 | 555 |

Neither attack panel establishes an improvement in mean survival.
Exploratory controls on separate ordinary, Veil and Pincer panels
used 1,024 pairs each starting at 1810001, 1812001 and 1814001.
The table gives Horizon minus each control in mean ticks. Fixed
forecast controls use one set of weights and cost settings for
the entire flight. The short planner keeps the conditional forecast
and truncates the track projection to 26 ticks.

| Panel | Ordinary forecast only | Fog forecast only | 26-tick projection |
| --- | ---: | ---: | ---: |
| Ordinary | -36.60 | +78.53 | -42.95 |
| Veil | +1.85 | -83.81 | -3.62 |
| Pincer | -42.57 | -9.26 | -4.08 |

For Veil, always using the specialist beat the conditional pilot by
83.81 ticks (paired 95% interval +46.12 to +122.47). For Pincer, always
using the ordinary forecast gained 42.57 ticks (+13.19 to +72.53).
All three intervals for the effect of extending the projection included
zero. These exploratory comparisons have no multiplicity adjustment.
The overall qualification measures the complete pilot and does not
isolate the effect of the longer horizon.
