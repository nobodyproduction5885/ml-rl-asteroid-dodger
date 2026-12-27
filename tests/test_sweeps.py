"""Tests covering hyperparameter sweep configuration utilities."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.asteroid_game.sweeps import (
    HyperparameterSweep,
    SweepConfigError,
    load_hyperparameter_sweep,
)


def _load_script_module() -> object:
    module_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_hparam_sweep.py"
    )
    spec = importlib.util.spec_from_file_location("run_hparam_sweep", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)  # type: ignore[call-arg]
    return module


def test_hyperparameter_sweep_iter_runs_cartesian_product():
    sweep = HyperparameterSweep(
        sweep_id="demo",
        description="Demo sweep",
        defaults={"num_episodes_total": 100, "batch_size": 32},
        grid={
            "batch_size": [32, 64],
            "epsilon_final": [0.1, 0.05],
        },
        tags=("ci",),
        metadata={"owner": "ml"},
    )
    runs = list(sweep.iter_runs())
    assert [run.run_id for run in runs] == [
        "demo-001",
        "demo-002",
        "demo-003",
        "demo-004",
    ]
    assert runs[0].parameters["batch_size"] == 32
    assert runs[1].parameters["epsilon_final"] == 0.05
    assert runs[0].metadata["tags"] == ["ci"]
    assert runs[0].metadata["owner"] == "ml"


def test_hyperparameter_sweep_requires_non_empty_grid_entries():
    sweep = HyperparameterSweep(
        sweep_id="demo",
        description="Demo",
        defaults={},
        grid={"batch_size": []},
    )
    with pytest.raises(SweepConfigError):
        list(sweep.iter_runs())


def test_load_hyperparameter_sweep_json_file():
    config_path = (
        Path(__file__).resolve().parents[1] / "configs" / "sweeps" / "rapid-eval.json"
    )
    sweep = load_hyperparameter_sweep(config_path)
    runs = list(sweep.iter_runs())
    assert sweep.sweep_id == "rapid-eval"
    assert len(runs) == 4
    assert runs[0].parameters["num_envs"] == 2
    assert runs[-1].parameters["epsilon_final"] == 0.05


def test_run_hparam_sweep_main_previews_runs(capsys):
    module = _load_script_module()
    exit_code = module.main(
        [
            str(
                Path(__file__).resolve().parents[1]
                / "configs"
                / "sweeps"
                / "rapid-eval.json"
            ),
            "--limit",
            "1",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "[rapid-eval-001]" in captured.out


def test_run_hparam_sweep_executes_runs(monkeypatch, capsys):
    module = _load_script_module()
    calls: list[dict] = []

    def _stub_train_agents(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(module, "_load_train_agents", lambda: _stub_train_agents)
    module._TRAIN_ARGUMENTS = {
        "num_episodes_total",
        "batch_size",
        "epsilon_start",
        "epsilon_final",
        "epsilon_decay",
        "target_update",
        "num_envs",
        "num_balls",
        "resume_player_path",
        "resume_adversary_path",
    }

    exit_code = module.main(
        [
            str(
                Path(__file__).resolve().parents[1]
                / "configs"
                / "sweeps"
                / "rapid-eval.json"
            ),
            "--limit",
            "1",
            "--run",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert calls
    assert calls[0]["num_episodes_total"] == 60
    assert "[RUN] rapid-eval-001" in captured.out
