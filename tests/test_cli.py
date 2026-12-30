"""The commands of the README, on the synthetic dataset."""

import csv
import json
import subprocess

import pytest
import yaml

from pokec_fairness import cli, report
from pokec_fairness.data import DATASETS


@pytest.fixture
def config(dataset, tmp_path, monkeypatch):
    spec, directory = dataset
    monkeypatch.setitem(DATASETS, "synthetic", spec)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "synthetic").symlink_to(directory)
    path = tmp_path / "config.yaml"
    content = {
        "name": "synthetic",
        "dataset": "synthetic",
        "target": "school",
        "sensitive": {"name": "age_25_or_over", "column": "AGE", "min_value": 25},
        "valid": {"exactly_one_of": ["school", "primary"], "positive": ["AGE"]},
        "drop_features": ["primary", "AGE", "gender"],
        "seeds": [0, 1],
        "hidden_dims": [8],
        "methods": ["mlp", "graphsage"],
        "training": {"max_epochs": 5},
    }
    path.write_text(yaml.safe_dump(content))
    return path


def test_run_then_figure(config, tmp_path):
    output = tmp_path / "output"
    cli.main(["run", str(config), "--data", str(tmp_path / "data"), "--output", str(output)])
    with (output / "runs.csv").open() as stream:
        runs = list(csv.DictReader(stream))
    assert [(row["method"], row["seed"]) for row in runs] == [
        ("mlp", "0"),
        ("mlp", "1"),
        ("graphsage", "0"),
        ("graphsage", "1"),
    ]
    assert json.loads((output / "run.json").read_text())["models_trained"] == 4

    runs_csv = str(output / "runs.csv")
    cli.main(["figure", runs_csv, runs_csv, str(tmp_path / "figure.png"), "--hidden", "8"])
    assert (tmp_path / "figure.png").read_bytes().startswith(b"\x89PNG")


def test_summary_is_the_mean_and_population_deviation_over_seeds():
    scores = dict.fromkeys(report.SCORES, 0.0)
    rows = [{"method": "m", "hidden": 8, **scores, "excess_gap": value} for value in (1.0, 3.0)]
    (line,) = report.summarise(rows)
    assert (line["seeds"], line["excess_gap_mean"], line["excess_gap_std"]) == (2, 2.0, 1.0)


def test_terminal_table_keeps_close_seeds_apart():
    """Three seeds within 0.1 point used to be printed as "± 0.0"."""
    scores = dict.fromkeys(report.SCORES, 0.0)
    rows = [{"method": "m", "hidden": 8, **scores, "excess_gap": gap} for gap in (-1.89, -1.94, -1.88)]
    last_line = report.format_summary(rows).splitlines()[-1]
    assert last_line.split() == ["m", "8", "3", "0.000", "-1.90", "(-1.94,", "-1.88)"]


def test_recorded_commit_flags_changes_to_the_code_only(tmp_path):
    def git(*arguments):
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.org"]
        subprocess.run(["git", "-C", str(tmp_path), *identity, *arguments], check=True, capture_output=True)

    for name in ("src", "configs", "results"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "file").write_text("before")
    (tmp_path / "uv.lock").write_text("before")
    git("init")
    git("add", ".")
    git("commit", "-m", "first")

    (tmp_path / "results" / "file").write_text("after")
    assert len(report._commit(tmp_path)) == 40
    (tmp_path / "src" / "file").write_text("after")
    assert report._commit(tmp_path).endswith("-modified")
