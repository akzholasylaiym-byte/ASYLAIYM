"""The three learning functions: value iteration's backup, Q-learning's choice and update."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma) -> np.ndarray:
    """One-step lookahead: q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2].

    ``p_next`` is indexed (action, state, next state), so ``p_next @ v`` has shape
    (action, state) and is transposed to line up with ``reward``. Orders that do not fit
    get -inf so that a maximum never picks them.
    """
    q = reward + gamma * (p_next @ v).T
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng) -> int:
    """With probability ``epsilon`` a random legal order, otherwise the best legal one.

    Ties go to the smaller order, because ``argmax`` returns the first maximum.
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask) -> None:
    """Move q[state, action] a fraction ``alpha`` towards reward + gamma * best next value."""
    target = reward + gamma * q[next_state, mask[next_state]].max()
    q[state, action] += alpha * (target - q[state, action])
