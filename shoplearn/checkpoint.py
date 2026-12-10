"""Save and load a ``Session`` as a versioned JSON file with a checksum.

JSON writes floats with enough digits to read back the identical number, so the table survives
bit for bit. Loading never executes anything from the file (unlike pickle).
"""

import dataclasses
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.session import Session, Settings

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """The file cannot be read or written; the message says why."""


def _checksum(data: dict) -> str:
    text = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _encode(session: Session) -> dict:
    settings = dataclasses.asdict(session.settings)
    if math.isinf(settings["half_life"]):
        settings["half_life"] = "inf"  # standard JSON has no infinity
    mask = legal_mask(session.settings.params)
    return {
        "settings": settings,
        "days": session.days,
        # Orders that do not fit hold -inf in the table and null in the file.
        "q": [[float(x) if ok else None for x, ok in zip(row, legal, strict=True)]
              for row, legal in zip(session.q, mask, strict=True)],
        "visits": session.visits.astype(int).tolist(),
        "env": session.env.get_state(),
        "agent_rng": session.agent_rng.bit_generator.state,
    }


def _decode(data: dict) -> Session:
    raw = dict(data["settings"])
    raw["half_life"] = float(raw["half_life"])
    settings = Settings(**raw)
    mask = legal_mask(settings.params)

    days = data["days"]
    if not (isinstance(days, int) and days >= 1):
        raise ValueError("bad number of days")
    q = np.array([[-np.inf if x is None else x for x in row] for row in data["q"]], dtype=float)
    if q.shape != mask.shape or not np.isfinite(q[mask]).all() or not np.isneginf(q[~mask]).all():
        raise ValueError("bad Q table")
    visits = np.array(data["visits"], dtype=float)
    if visits.shape != mask.shape or not (visits >= 0).all():
        raise ValueError("bad visit counts")

    env = InventoryEnv(settings.params)
    env.set_state(data["env"])
    if data["env"]["stock"] is None or data["env"]["rng"] is None:
        raise ValueError("the shop was never started")
    if data["env"]["day"] >= settings.params.horizon:
        raise ValueError("the saved episode is already over")
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = data["agent_rng"]
    return Session(settings, days, q, visits, env, agent_rng)


def save(session: Session, path: Path) -> None:
    """Write the checkpoint atomically: ``path`` holds either the old file or the whole new one."""
    data = _encode(session)
    document = {"format": FORMAT, "version": VERSION, "sha256": _checksum(data), "data": data}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            # No trailing newline: cutting off even one byte then breaks the JSON.
            json.dump(document, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise CheckpointError(f"cannot write {path}: {exc.strerror or exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)  # already gone after a successful replace


def load(path: Path) -> Session:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: If the file is missing, damaged or of another format version.
    """
    try:
        document = json.loads(path.read_bytes().decode("utf-8"))
    except OSError as exc:
        raise CheckpointError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except (ValueError, RecursionError) as exc:
        raise CheckpointError(f"{path} is damaged or not a checkpoint") from exc

    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    if document.get("version") != VERSION:
        raise CheckpointError(
            f"{path} has format version {document.get('version')!r}; this program reads {VERSION}")
    try:
        if document["sha256"] != _checksum(document["data"]):
            raise ValueError("checksum mismatch")
        return _decode(document["data"])
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise CheckpointError(f"{path} is damaged: its contents do not check out") from exc
