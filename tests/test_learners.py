import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_follows_the_rules_of_the_shop():
    core.check_bellman_backup(bellman_backup)


def test_choice_and_update_follow_the_rules_of_q_learning():
    core.check_q_learning(epsilon_greedy, q_update)


def test_greedy_ties_go_to_the_smaller_order():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    assert epsilon_greedy(q, 3, 0.0, mask, np.random.default_rng(0)) == 0
