import json
import os

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.session import Session, Settings


@pytest.fixture
def saved(tmp_path):
    session = Session.new(Settings(fee=200, seed=3))
    session.train(137)
    path = tmp_path / "shop.ckpt"
    checkpoint.save(session, path)
    return path


@pytest.mark.parametrize("first", [1, 99, 100, 101, 357])
def test_resume_from_file_is_bit_for_bit(tmp_path, first):
    """Around day 100 the episode is cut off, the easiest place to lose something."""
    settings = Settings(fee=200, seed=3)
    path = tmp_path / "shop.ckpt"
    start = Session.new(settings)
    start.train(first)
    checkpoint.save(start, path)
    resumed = checkpoint.load(path)
    resumed.train(500 - first)

    whole = Session.new(settings)
    whole.train(500)
    assert resumed.q.tobytes() == whole.q.tobytes()
    assert np.array_equal(resumed.visits, whole.visits)
    assert resumed.env.get_state() == whole.env.get_state()
    assert resumed.agent_rng.bit_generator.state == whole.agent_rng.bit_generator.state


def test_resume_does_not_replay_old_days(saved, monkeypatch):
    session = checkpoint.load(saved)
    steps = []
    original = session.env.step
    monkeypatch.setattr(session.env, "step", lambda a: steps.append(a) or original(a))
    session.train(10)
    assert len(steps) == 10
    assert session.days == 147


def test_infinite_half_life_survives_the_file(tmp_path):
    session = Session.new(Settings(fee=0, seed=0, half_life=float("inf")))
    session.train(5)
    checkpoint.save(session, tmp_path / "a.ckpt")
    assert checkpoint.load(tmp_path / "a.ckpt").settings == session.settings


def test_every_truncation_is_detected(saved):
    whole = saved.read_bytes()
    for length in range(0, len(whole), 37):
        saved.write_bytes(whole[:length])
        with pytest.raises(CheckpointError):
            checkpoint.load(saved)
    saved.write_bytes(whole[:-1])
    with pytest.raises(CheckpointError):
        checkpoint.load(saved)


@pytest.mark.parametrize("content", [b"", b"\x00\xff\xfe", b"[1, 2]", b"{}", b"[" * 100_000])
def test_garbage_is_rejected(tmp_path, content):
    path = tmp_path / "bad.ckpt"
    path.write_bytes(content)
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_changed_value_fails_the_checksum(saved):
    document = json.loads(saved.read_text())
    document["data"]["days"] += 1
    saved.write_text(json.dumps(document))
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(saved)


def test_other_version_is_refused(saved):
    document = json.loads(saved.read_text())
    document["version"] = 99
    saved.write_text(json.dumps(document))
    with pytest.raises(CheckpointError, match="version 99"):
        checkpoint.load(saved)


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="cannot read"):
        checkpoint.load(tmp_path / "nothing.ckpt")


def test_failed_write_keeps_the_old_file(saved, monkeypatch):
    before = saved.read_bytes()
    session = checkpoint.load(saved)
    session.train(1)

    def disk_full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", disk_full)
    with pytest.raises(CheckpointError, match="disk full"):
        checkpoint.save(session, saved)
    assert saved.read_bytes() == before
    assert list(saved.parent.iterdir()) == [saved]
