"""The three learning functions from Lab 07: Bellman backup, epsilon-greedy choice, Q update."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (states x actions).

    Entries of orders that do not fit are meaningless; the caller masks them out.
    """
    # p_next is (actions, states, states); p_next @ v sums over the LAST axis (the next state s2)
    # and gives (actions, states). Transpose to (states, actions) to match reward.
    expected_next_value = p_next @ v
    return reward + gamma * expected_next_value.T


def epsilon_greedy(q, state, epsilon, mask, rng) -> int:
    """With probability epsilon a uniformly random order that fits, otherwise the best one."""
    legal = np.flatnonzero(mask[state])  # orders that fit on the shelf
    if rng.random() < epsilon:
        return int(rng.choice(legal))  # explore: uniform over legal orders
    row = np.where(mask[state], q[state], -np.inf)
    return int(np.argmax(row))  # exploit: best legal order, ties go to the smaller one


def q_update(q, state, action, reward, next_state, alpha, gamma, mask) -> None:
    """Update q[state, action] in place with one Q-learning step."""
    best_next = np.max(np.where(mask[next_state], q[next_state], -np.inf))
    # Always bootstrap: the calendar cut is truncation, not termination.
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
