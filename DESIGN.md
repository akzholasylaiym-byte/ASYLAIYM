# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed | Why |
|---|---|---|
| Q table | saved | It is what was learned. |
| Visit counts | saved | The step size of a pair depends on how often it was updated. |
| Shop: stock, day of the episode, demand generator state | saved (`env.get_state()`) | The next demand and the next 100-day cut must be the same. |
| Agent's random generator state | saved | The next exploration draws must be the same. |
| Fee, seed, alpha, half-life, epsilon | saved | Used on resume and to refuse mismatched settings. |
| Total days trained | saved | `evaluate` reports it; it cannot be derived reliably from the rest. |
| Legal-order mask, shop parameters | recomputed | They follow from the fee and the fixed shop. |
| Greedy policy, score, optimum, regret, hash | recomputed | They follow from Q and the shop, so a saved copy could only disagree. |

The program is deterministic, so saving only the settings and the number of days and replaying them
would give the same table. It does not do that because the assignment requires memory, not replay,
and because the cost of replay grows with all days ever trained: each new session would pay again
for every earlier one. Replay would also break silently if anything in the computation changed
between sessions, such as the learning functions, the shop code or NumPy's random streams. The
result would be a table the earlier session never had.

## 2. Tools and storage

| Choice | Alternative considered | Why this one |
|---|---|---|
| **Checkpoint:** JSON with a format name, version number and SHA-256 | `pickle`, or NumPy `.npz` | JSON is readable and loading it runs no code (pickle can). It holds the 128-bit generator states as they are, and floats read back bit for bit. `.npz` is compact but needs a second encoding for the generator states. The tables are tiny, so size does not matter. |
| **Command line:** `argparse` | `click` | It is in the standard library, supports subcommands and custom types, and reports bad arguments without a traceback. `click` would add a dependency for no needed feature. |
| **Tests:** `pytest` | `unittest` | Parametrised cases and the `tmp_path` and `monkeypatch` fixtures keep the tests short. |
| **Pinning:** `requirements.txt` with `==` | `uv` with `uv.lock` | Needs only `venv` and `pip`, which come with Python. The cost: no file hashes, and the list is kept by hand. |
| **CI:** GitHub Actions | GitLab CI | The repository is on GitHub, so nothing else has to be connected. It runs `ruff` and `pytest` on Python 3.12. |

Two choices in how they are used:

- The file is written to a temporary file and then moved over the target with `os.replace`, so an
  interrupted write leaves the old checkpoint intact. This matters when `--out` equals `--resume`.
- `Settings` is the one place that checks ranges, for the command line and for loaded files alike.

## 3. Failure behaviour

Every failure below exits with a non-zero code, prints a message on standard error without a
traceback, and writes no `--out`.

| Failure | What the program does | Test |
|---|---|---|
| Checkpoint missing or unreadable | `cannot read ...` | `test_missing_file`, `test_damaged_and_missing_checkpoints` |
| Truncated or garbage file | `... is damaged or not a checkpoint` | `test_every_truncation_is_detected`, `test_garbage_is_rejected` |
| Valid JSON with a changed value | checksum fails: `... is damaged` | `test_changed_value_fails_the_checksum` |
| Other format version | names both versions | `test_other_version_is_refused` |
| Argument missing or out of range | usage line or `error: ...` | `test_bad_arguments` |
| Resume with other settings | `... does not match the checkpoint` | `test_resume_with_other_settings` |
| Output cannot be written | `cannot write ...`, old file kept | `test_unwritable_output`, `test_failed_write_keeps_the_old_file` |

**Not handled:** two runs writing the same checkpoint at the same time. Each write is atomic, so the
file is never half written, but the later run replaces the earlier one and its days are lost.
Handling it would take a lock file held from load to save, with care for locks left behind by a
crashed run.

The checksum detects accidental damage only. Someone who edits the file can also recompute it.

## 4. AI-use declaration

I used **Claude (Anthropic), as a coding agent**. From the assignment text and the course template
it produced `shoplearn/` (for `learners.py` see below), `tests/`, `requirements.txt`,
`pyproject.toml`, the CI workflow, the additions to `.gitignore`, `README.md`, this file, and the
commits and their messages. It built them in one working session.

The three functions in `learners.py` are the ones from my Lab 07 notebook. As declared in Lab 07,
Claude wrote their code there too.

A second AI review (Claude, a separate chat) checked the program against the assignment contract
and pointed out the placeholder clone URL in the README, which was then fixed.

`lab08_core.py` and the DESIGN.md template come from the course.
