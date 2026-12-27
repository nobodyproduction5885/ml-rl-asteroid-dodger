from scripts import quality_gate, run_health_checks


def test_quality_gate_dry_run(capsys):
    exit_code = quality_gate.main(["--dry-run"])
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "quality-gate" in output


def test_quality_gate_compiles_all_python_sources():
    commands = {command.name: command.argv for command in quality_gate.COMMANDS}

    assert commands["compileall"][-4:] == ["src", "tests", "scripts", "examples"]


def test_quality_gate_audits_dependencies_fail_closed():
    commands = {command.name: command.argv for command in quality_gate.COMMANDS}
    audit = commands["pip-audit"]

    assert "--vulnerability-service" in audit
    assert "osv" in audit
    assert "--strict" in audit
    assert "--extra-index-url" in audit


def test_run_health_checks(tmp_path, capsys):
    output_file = tmp_path / "health.json"
    exit_code = run_health_checks.main(
        [
            "--num-asteroids",
            "1",
            "--max-timesteps",
            "5",
            "--steps",
            "1",
            "--output",
            str(output_file),
        ]
    )
    assert exit_code == 0
    data = output_file.read_text()
    assert "readiness" in data
