# Asteroid Dodger

**Research demo · Experimental** · Source under review

Train and evaluate an agent in an obstacle-avoidance game with a headless evaluation path.

[Current scope](docs/STATUS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## Generate and review a policy

From a source checkout with Python 3.11 or newer, run the offline experiment.

```sh
python -I -B -S scripts/dodge_lab.py --seed 25001 --size 24
```

Open the printed `review.html` path to replay both ships on the same asteroid
patterns. The command runs regression tests, tunes 12 rule-based policies,
then compares the selected policy with two controls on separate seeds.
It requires no installed packages, game window, model files or network.
See the [experiment guide](docs/DODGE_LAB.md) to adjust the search.

With NumPy and a CPU build of PyTorch installed, you can also
[train and compare a neural agent](docs/DODGE_LAB.md#compare-cpu-neural-agents).
The optional comparison uses fresh test seeds and saves verified weights
beside the report.

To compare two training rewards over multiple seeds, run the
[training campaign](docs/DODGE_LAB.md#compare-training-rewards). It tests
saved models at three stages and shows the results alongside paired replays.

The [Storm curriculum](docs/DODGE_LAB.md#storm-curriculum) compares
shuffled training, staged training and staged training with a planner
as a temporary teacher. One network flies Storm and two moving-gap
patterns. All gameplay, checkpoint selection and evaluation run headlessly.

[Failure replay](docs/DODGE_LAB.md#failure-replay) continues training from
the guided checkpoint or a retained champion. It mines Storm collisions,
generates targeted Ambush layouts and rehearses previously cleared gaps.
The report compares both networks and a planner on fresh flights.

[Deep flight](docs/DODGE_LAB.md#deep-flight) trains three independent
networks over three generations. It forecasts visible collisions up to
26 ticks ahead and adds a faster, staggered Barrage to the comparison.

[Motion and endurance](docs/DODGE_LAB.md#motion-and-endurance) compares
the deterministic straight forecast, the frozen deep flight champion
and a newly trained network. It measures how diagonal motion, limited
visibility and longer flights affect each pilot.

[Memory and tracking](docs/DODGE_LAB.md#memory-and-tracking) follows
previously seen rocks through fog and learns where unseen rocks could
cross the ship. The comparison includes a tracker alone, a route
planner and the same recurrent network with its memory reset each tick.

[Adaptive risk and extended survival](docs/DODGE_LAB.md#adaptive-risk-and-extended-survival)
replays the planner's final decisions from two memory experiments.
It tunes how much to trust their predictions and compares four
pilots on new flights lasting up to 7,680 ticks.

[GPU training and emergency decisions](docs/DODGE_LAB.md#gpu-training-and-emergency-decisions)
uses longer failure replays to train a strategy selector and compares
six pilots through 15,360 ticks. Use `--device cuda` in the memory
or escape lab to require NVIDIA training. Run
`python -I -B scripts/benchmark_training.py` to time both devices
and verify that repeated training reproduces the weights.

[Endurance qualification](docs/DODGE_LAB.md#endurance-qualification)
trains five selectors together on NVIDIA hardware. A headless Rust
simulator compares the frozen validation winner with Safe routes on
100, 500 and 2,000 separate layouts. Replay verifies the results
before the experiment saves a local champion.

[Predictive escape](docs/DODGE_LAB.md#predictive-escape) tests whether
anticipating unseen crossings leaves enough room to turn. It trains a
new recurrent forecast on NVIDIA hardware and two encounter generators
against the existing selector. A frozen challenger and both controls fly
10,000 new Endurance layouts twice, with every route checked on replay.

[Hybrid Endurance](docs/DODGE_LAB.md#hybrid-endurance) trains on ordinary
flights and attacks emerging from fog. The pilot switches between the
incumbent selector and predictive escape as the risk changes. Both controls
and the frozen hybrid fly the same 25,000 fresh layouts through 30,720
ticks. The runner verifies every path before registering a winner locally.

[Relay Endurance](docs/DODGE_LAB.md#relay-endurance) trains fresh fog
attacks against the promoted Hybrid. A second recurrent model learns
where threats can emerge and hands control back to Hybrid when its
forecasts show little variation across nearby lanes. Both pilots fly a
new set of 25,000 paired layouts with the same six survival milestones.

[Horizon Endurance](docs/DODGE_LAB.md#horizon-endurance) follows visible
asteroid tracks up to 42 ticks ahead. It uses a specialist forecast near
the fog when the ordinary model predicts elevated risk. Five historical
collisions guide development. A separate 50,000-layout comparison against
Hybrid determines whether the challenger earns a local promotion.

## Try a small example

Start with [`examples/evaluate_no_render.py`](examples/evaluate_no_render.py).

Use a recorded seed and checkpoint for a headless evaluation. Compare rewards over the same number of episodes. Keep optional Prometheus metrics on loopback.

## Scope and data

The Gym wrapper is headless. Optional monitoring can listen beyond this machine when enabled. Use a loopback metrics address for local trials.

Use fictional inputs in a separate workspace. Keep credentials, personal data, exports and backups outside the checkout.

## Check the source

Use a dedicated Python environment that meets the [project requirements](pyproject.toml). Install the Python `build` frontend in that environment before building a wheel. Start in a clean checkout at the repository root.

```sh
python -m build --wheel
```

These checks cover selected components. See [validation boundaries](docs/STATUS.md) before using the results to assess a release.

## License

[Source-available evaluation](LICENSE) applies to the original project material. Third-party components retain their own terms.
