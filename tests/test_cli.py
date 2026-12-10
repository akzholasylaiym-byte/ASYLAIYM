"""The contract of the assignment, run the way a user runs it."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)


def train(out, days, *extra, fee=200, seed=1):
    return run("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)


def evaluate(path):
    result = run("evaluate", path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def assert_clean_failure(result):
    assert result.returncode != 0
    assert result.stderr.strip()
    assert "Traceback" not in result.stderr


def test_several_sessions_give_the_same_table_as_one(tmp_path):
    parts, whole = tmp_path / "parts.ckpt", tmp_path / "whole.ckpt"
    assert train(parts, 150).returncode == 0
    assert train(parts, 1, "--resume", parts).returncode == 0
    assert train(parts, 249, "--resume", parts).returncode == 0
    assert train(whole, 400).returncode == 0
    assert evaluate(parts) == evaluate(whole)


def test_evaluate_report(tmp_path):
    path = tmp_path / "shop.ckpt"
    train(path, 300)
    report = evaluate(path)
    assert set(report) >= {"days_trained", "fee", "seed", "score", "optimum", "regret",
                           "policy", "q_sha256"}
    assert (report["days_trained"], report["fee"], report["seed"]) == (300, 200, 1)
    assert report["regret"] == report["optimum"] - report["score"]
    assert report["regret"] >= -1e-6
    assert len(report["policy"]) == 11
    assert all(0 <= order <= 10 - stock for stock, order in enumerate(report["policy"]))


def test_compare_report():
    result = run("compare", "--fee", 200, "--days", 200, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert [r["route"] for r in report["routes"]] == [
        "order-up-to sweep", "value iteration", "Q-learning"]
    assert all({"runs", "regret_mean", "score_sd"} <= set(r) for r in report["routes"])


@pytest.mark.parametrize("args", [
    ["--fee", "-1", "--days", "5", "--seed", "0"],
    ["--fee", "1.5", "--days", "5", "--seed", "0"],
    ["--fee", "9" * 400, "--days", "5", "--seed", "0"],
    ["--fee", "0", "--days", "0", "--seed", "0"],
    ["--fee", "0", "--days", "5", "--seed", "-2"],
    ["--fee", "0", "--days", "5"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--alpha", "0"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--half-life", "nan"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "2"],
])
def test_bad_arguments(tmp_path, args):
    out = tmp_path / "shop.ckpt"
    assert_clean_failure(run("train", *args, "--out", out))
    assert not out.exists()


@pytest.mark.parametrize("change", [
    {"fee": 201}, {"seed": 2}, {"extra": ("--alpha", "0.4")},
    {"extra": ("--half-life", "inf")}, {"extra": ("--epsilon", "0.3")},
])
def test_resume_with_other_settings(tmp_path, change):
    saved, out = tmp_path / "shop.ckpt", tmp_path / "new.ckpt"
    train(saved, 10)
    extra = change.pop("extra", ())
    result = train(out, 10, "--resume", saved, *extra, **change)
    assert_clean_failure(result)
    assert "does not match" in result.stderr
    assert not out.exists()


def test_resume_accepts_the_same_settings(tmp_path):
    saved = tmp_path / "shop.ckpt"
    train(saved, 10, "--alpha", "0.3")
    assert train(saved, 10, "--resume", saved, "--alpha", "0.30").returncode == 0
    assert train(saved, 10, "--resume", saved).returncode == 0  # saved alpha applies


def test_damaged_and_missing_checkpoints(tmp_path):
    saved, out = tmp_path / "shop.ckpt", tmp_path / "new.ckpt"
    train(saved, 10)
    saved.write_bytes(saved.read_bytes()[:100])
    for path in (saved, tmp_path / "missing.ckpt", tmp_path):
        assert_clean_failure(run("evaluate", path))
        assert_clean_failure(train(out, 10, "--resume", path))
        assert not out.exists()


def test_unwritable_output(tmp_path):
    assert_clean_failure(train(tmp_path / "no" / "such" / "dir.ckpt", 5))
    assert_clean_failure(train(tmp_path, 5))
