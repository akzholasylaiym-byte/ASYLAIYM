# shoplearn: a shop manager that remembers

A Q-learning agent that learns how many units a one-product shop should order each morning. It
saves what it learned and continues in a later run: training in several sessions gives exactly the
same table as training once.

## Setup

You need git and **Python 3.12**.

```bash
git clone https://github.com/akzholasylaiym-byte/ASYLAIYM.git
cd ASYLAIYM
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: py -3.12 -m venv .venv, then .venv\Scripts\activate
pip install -r requirements.txt
```

Run all commands below from the repository root.

## Train, resume, evaluate

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 1 --out shop.ckpt
python -m shoplearn train --fee 200 --days 2000 --seed 1 --out shop.ckpt --resume shop.ckpt
python -m shoplearn evaluate shop.ckpt
```

`evaluate` prints one JSON object: the days trained, the score of the learned policy, the optimum
(from value iteration), the regret between them, the policy (order for stock 0 to 10) and a
SHA-256 of the Q table.

| `train` option | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee | integer >= 0 | required |
| `--days` | days to train in this run | integer >= 1 | required |
| `--seed` | seed of the run | integer >= 0 | required |
| `--out` | checkpoint to write | file path in an existing folder | required |
| `--resume` | checkpoint to continue from | file path | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |

With `--resume`, `--fee` and `--seed` must match the file. The last three may be left out; if
given, they must match too.

## Compare the three routes

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Runs the order-up-to sweep, value iteration and Q-learning on the same shop.

## Tests

```bash
pytest
ruff check .
```

GitHub Actions runs both on every push.

## Layout

| path | contents |
|---|---|
| `lab08_core.py` | the shop and harness supplied by the course (unchanged) |
| `shoplearn/learners.py` | Bellman backup, epsilon-greedy choice, Q update |
| `shoplearn/session.py` | settings and the resumable learning loop |
| `shoplearn/checkpoint.py` | saving and loading |
| `shoplearn/cli.py` | the command line |
| `tests/` | tests |

Design decisions are in [DESIGN.md](DESIGN.md).
