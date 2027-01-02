# Asteroid Dodger · Current scope

Train and evaluate an agent in an obstacle-avoidance game with a headless evaluation path.

The Gym wrapper is headless. Optional monitoring can listen beyond this machine when enabled. Use a loopback metrics address for local trials.

## Validation boundaries

The [offline policy experiment](DODGE_LAB.md) measures rule-based avoidance
in the single-player simulator. It uses visible game coordinates and the
simulator's point collision test. The replay visualizes saved positions.
Results do not establish neural training quality, Gym rendering, adversarial
performance or interactive game performance.

The [optional DQN comparison](DODGE_LAB.md#compare-cpu-neural-agents)
trains one CPU model for each asteroid count. It measures greedy play after
a fixed training budget and checks the saved weights. A single training
seed per difficulty gives limited evidence about learning across runs.

The [training campaign](DODGE_LAB.md#compare-training-rewards) compares
two DQN reward functions with common risk sensors, three training seeds
and checkpoint selection on separate validation flights. The new inputs
and training schedule differ from the original raw-observation experiment.
Compare rewards within the campaign. Cross-run differences cannot identify
the effect of reward shaping alone.

The [Storm curriculum](DODGE_LAB.md#storm-curriculum) tests whether a
single neural policy can handle random asteroids and synchronized rows
with shifting openings. It uses the same simulator and scoring rules as
the other experiments. Planner guidance is confined to training. During
evaluation the planner flies separately as a reference.

[Failure replay](DODGE_LAB.md#failure-replay) checks each previously
cleared Gates and Slalom flight on two panels before promoting a local
champion. These checks cover sampled seeds. Ambush tests a specific
family of attacks on the starting lane. Results may differ on unseen
layouts or after further rounds of training.

[Deep flight](DODGE_LAB.md#deep-flight) evaluates three independent
initializations on a shared set of five patterns. Its learned policy
uses projections of visible rocks and straight ship motion. A separate
reachability search supplies labels only during training. The results
depend on the simulator's fixed geometry and discrete collision rule.

[Motion and endurance](DODGE_LAB.md#motion-and-endurance) varies velocity
per spawn, reflects rocks at the side walls and hides contacts behind
a moving rectangle. All policies receive forecasts from the same visible
positions and velocities. The experiment does not estimate velocities
from pixels or retain tracks during occlusion.

[Memory and tracking](DODGE_LAB.md#memory-and-tracking) adds a separate
Endurance experiment. Known tracks assume perfectly measured, constant
velocity between wall reflections. The network estimates the risk of
newly discovered rocks. A low prediction error does not guarantee a
higher survival rate. Compare flight outcomes separately.

[Adaptive risk](DODGE_LAB.md#adaptive-risk-and-extended-survival)
uses previous Endurance outcomes for tuning. Only fresh flights count
as test evidence. Each survival milestone is part of a longer flight.
The report keeps the unweighted planner as the reference.

[GPU training and emergency decisions](DODGE_LAB.md#gpu-training-and-emergency-decisions)
adds explicit CUDA verification for recurrent and selector training.
The experimental selector must preserve the longest known escape.
Automated paired flights extend the benchmark to 15,360 ticks.
The historical planner remains the deterministic reference.

[Endurance qualification](DODGE_LAB.md#endurance-qualification)
adds a separate Rust evaluator and a local champion registry. The
qualification command requires CUDA and a native Rust toolchain.
The original Python experiments work without Rust.

[Predictive escape](DODGE_LAB.md#predictive-escape) trains a forecast
of obscured crossings and two attack distributions against the selector.
Its 10,000 independent test cases are now historical data.

[Hybrid Endurance](DODGE_LAB.md#hybrid-endurance) switches between
the incumbent selector and a planner trained on fog emergence. It
scores 25,000 new ordinary layouts up to 30,720 ticks. Separate attack
tests can expose weaknesses but cannot promote a pilot. The local
[offline review](DODGE_LAB.md#offline-flight-review) checks saved evidence.
Only the campaign runner can replay the models and register the result.

[Relay Endurance](DODGE_LAB.md#relay-endurance) uses the entire promoted
Hybrid as its baseline. The runner refits both attack generators against
that baseline, trains a second forecast with Veil examples and tests
adaptive switching on a separate set of 25,000 layouts. The offline
reader checks both attack panels and the saved qualification. A failed
promotion leaves the incumbent bundle in place.

[Horizon Endurance](DODGE_LAB.md#horizon-endurance) scores ten profiles
on 4,096 validation layouts and freezes one for 50,000 new paired flights.
It uses the promoted Hybrid as the control. The five targeted failures
are development evidence only. All six survival milestones, the minimum
gain, statistical support and the short-warning requirement still apply.

Start with the [source instructions](../README.md) and the [example or implementation](../examples/evaluate_no_render.py). Compare the observed result with the expected behavior before relying on it.

Run `python scripts/check-public-source.py` with Python 3.10 or later for an offline link and inventory check. It does not install dependencies, start a service or validate application behavior.

## Roadmap and limits

The status labels below come from source or project notes. A TODO records an idea without a delivery date or commitment.

- **Source TODO** · Record adversary rewards to inspect exploitability gaps. [Source](../scripts/eval_pipeline.py)
- **Unavailable** · The headless Gym wrapper does not render. [Source](../src/asteroid_game/gym_env.py)

## Test references

- [`tests/test_dodge_lab.py`](../tests/test_dodge_lab.py)
- [`tests/test_compare_dqn.py`](../tests/test_compare_dqn.py)
- [`tests/test_train_campaign.py`](../tests/test_train_campaign.py)
- [`tests/test_storm_curriculum.py`](../tests/test_storm_curriculum.py)
- [`tests/test_storm_replay.py`](../tests/test_storm_replay.py)
- [`tests/test_deep_flight.py`](../tests/test_deep_flight.py)
- [`tests/test_motion_lab.py`](../tests/test_motion_lab.py)
- [`tests/test_memory_lab.py`](../tests/test_memory_lab.py)
- [`tests/test_adaptive_lab.py`](../tests/test_adaptive_lab.py)
- [`tests/test_escape_lab.py`](../tests/test_escape_lab.py)
- [`tests/test_qualification.py`](../tests/test_qualification.py)
- [`tests/test_predictive_lab.py`](../tests/test_predictive_lab.py)
- [`tests/test_hybrid_lab.py`](../tests/test_hybrid_lab.py)
- [`tests/test_horizon.py`](../tests/test_horizon.py)
- [`tests/test_relay_lab.py`](../tests/test_relay_lab.py)
- [`tests/test_endurance_review.py`](../tests/test_endurance_review.py)
- [`tests/test_adversarial_components.py`](../tests/test_adversarial_components.py)
- [`tests/test_agents.py`](../tests/test_agents.py)
- [`tests/test_cli.py`](../tests/test_cli.py)

## Reporting results

Record the commit, operating system, tool versions, exact command and observed output. Distinguish source checks from interactive use, installation and release qualification. Mark checks that require unavailable inputs as unverified.
