import numpy as np
import pytest

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.session import GAMMA, Session, Settings

SETTINGS = Settings(fee=200, seed=3)


def reference_q(settings, days):
    """The table inside the supplied ``run_q_learning``, caught through the update function."""
    seen = {}

    def spy(q, *args):
        seen["q"] = q
        q_update(q, *args)

    core.run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, spy,
                        settings.alpha, settings.half_life, settings.epsilon)
    return seen["q"]


@pytest.mark.parametrize("settings", [
    SETTINGS,
    Settings(fee=0, seed=0, alpha=1.0, half_life=float("inf"), epsilon=1.0),
    Settings(fee=500, seed=11, alpha=0.1, half_life=5.0, epsilon=0.0),
])
def test_same_table_as_run_q_learning(settings):
    session = Session.new(settings)
    session.train(750)
    assert np.array_equal(session.q, reference_q(settings, 750))


def test_two_calls_equal_one():
    once, twice = Session.new(SETTINGS), Session.new(SETTINGS)
    once.train(250)
    twice.train(100)
    twice.train(150)
    assert np.array_equal(once.q, twice.q)
    assert once.days == twice.days == 250


@pytest.mark.parametrize("bad", [
    {"fee": -1}, {"seed": -1}, {"alpha": 0.0}, {"alpha": 1.5}, {"half_life": 0.0},
    {"half_life": float("nan")}, {"epsilon": -0.1}, {"epsilon": 1.1},
])
def test_settings_out_of_range_are_rejected(bad):
    with pytest.raises(ValueError):
        Settings(**({"fee": 0, "seed": 0} | bad))
