"""The command line: train, evaluate, compare."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from lab08_core import (
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from shoplearn import checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.session import GAMMA, Session, Settings


def _at_least(minimum: int):
    """An argparse type: an integer that is >= ``minimum``."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, got {value}")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shoplearn", allow_abbrev=False,
                                     description="A Q-learning shop manager that remembers.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="learn and save a checkpoint", allow_abbrev=False)
    train.add_argument("--fee", type=_at_least(0), required=True, help="delivery fee")
    train.add_argument("--days", type=_at_least(1), required=True, help="days in this run")
    train.add_argument("--seed", type=_at_least(0), required=True)
    train.add_argument("--out", type=Path, required=True, help="checkpoint to write")
    train.add_argument("--resume", type=Path, help="checkpoint to continue from")
    # No defaults here: on resume we must know whether the user typed the option.
    # The defaults live in Settings, which also checks the ranges.
    train.add_argument("--alpha", type=float, help="first step size (default 0.5)")
    train.add_argument("--half-life", type=float, help="step-size half-life (default 50)")
    train.add_argument("--epsilon", type=float, help="exploration (default 0.2)")
    train.set_defaults(run=run_train)

    evaluate = commands.add_parser("evaluate", help="score the saved policy", allow_abbrev=False)
    evaluate.add_argument("file", type=Path)
    evaluate.set_defaults(run=run_evaluate)

    compare = commands.add_parser("compare", help="the three routes of Lab 07",
                                  allow_abbrev=False)
    compare.add_argument("--fee", type=_at_least(0), required=True)
    compare.add_argument("--days", type=_at_least(1), required=True)
    compare.add_argument("--n-seeds", type=_at_least(2), required=True)
    compare.set_defaults(run=run_compare)
    return parser


def run_train(args: argparse.Namespace) -> None:
    given = {name: value for name in ("fee", "seed", "alpha", "half_life", "epsilon")
             if (value := getattr(args, name)) is not None}
    requested = Settings(**given)  # checks every range, also on resume

    if args.resume is None:
        session = Session.new(requested)
    else:
        session = checkpoint.load(args.resume)
        for name, value in given.items():
            saved = getattr(session.settings, name)
            if value != saved:
                option = "--" + name.replace("_", "-")
                raise ValueError(f"{option} {value} does not match the checkpoint ({saved})")

    session.train(args.days)
    checkpoint.save(session, args.out)
    print(f"trained {args.days} days ({session.days} in total), saved to {args.out}")


def run_evaluate(args: argparse.Namespace) -> None:
    session = checkpoint.load(args.file)
    params = session.settings.params
    policy = greedy_policy(session.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    table = np.ascontiguousarray(session.q, dtype="<f8")
    print(json.dumps({
        "days_trained": session.days,
        "fee": session.settings.fee,
        "seed": session.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": hashlib.sha256(table.tobytes()).hexdigest(),
    }, allow_nan=False))


def run_compare(args: argparse.Namespace) -> None:
    comparison = compare_strategies(
        Settings(fee=args.fee, seed=0).params, GAMMA,
        backup=bellman_backup, choose_action=epsilon_greedy, update=q_update,
        q_steps=args.days, seeds=tuple(range(args.n_seeds)),
    )
    # Wall-clock time is left out so that the same command prints the same output.
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"}
              for row in comparison.rows()]
    print(json.dumps({
        "fee": args.fee,
        "days": args.days,
        "n_seeds": args.n_seeds,
        "optimum": comparison.optimum,
        "routes": routes,
    }, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    """Run one command. Expected failures become one line on stderr, never a traceback."""
    args = build_parser().parse_args(argv)  # exits with code 2 on a bad argument
    try:
        args.run(args)
    except (checkpoint.CheckpointError, ValueError, ArithmeticError, RuntimeError,
            MemoryError, np.linalg.LinAlgError) as exc:
        print(f"error: {exc or type(exc).__name__}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted, nothing was saved", file=sys.stderr)
        return 130
    return 0
