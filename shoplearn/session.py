"""Q-learning that can stop and continue: the loop of ``run_q_learning``, with its state kept."""

import math
from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    """What stays fixed over all sessions of one learner. Invalid values raise ValueError."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self) -> None:
        if not (isinstance(self.fee, int) and self.fee >= 0):
            raise ValueError("fee must be an integer >= 0")
        if not (isinstance(self.seed, int) and self.seed >= 0):
            raise ValueError("seed must be an integer >= 0")
        # Written as "not (inside)" so that NaN is rejected too.
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not self.half_life > 0:
            raise ValueError("half-life must be > 0 (inf is allowed)")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")

    @property
    def params(self) -> ShopParams:
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class Session:
    """Everything the next day of learning depends on."""

    settings: Settings
    days: int
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator

    @classmethod
    def new(cls, settings: Settings) -> "Session":
        """A learner that has seen nothing, seeded exactly like ``run_q_learning``."""
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        env = InventoryEnv(settings.params)
        env.reset(seed=env_seed)
        mask = legal_mask(settings.params)
        return cls(
            settings=settings,
            days=0,
            q=np.where(mask, 0.0, -np.inf),
            visits=np.zeros(mask.shape),
            env=env,
            agent_rng=np.random.default_rng(agent_seed),
        )

    def train(self, n_days: int) -> None:
        """Live ``n_days`` more days in the shop.

        Raises:
            OverflowError: If the values stop being finite (an absurdly large fee).
        """
        s = self.settings
        mask = legal_mask(s.params)
        state = self.env.get_state()["stock"]
        for _ in range(n_days):
            action = epsilon_greedy(self.q, state, s.epsilon, mask, self.agent_rng)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = s.alpha / (1.0 + self.visits[state, action] / s.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, mask)
            state = next_state
            # A cut-off episode restarts at once, so a saved shop is always ready to step.
            if terminated or truncated:
                state, _ = self.env.reset()  # no seed: the demand stream continues
            self.days += 1
            if not math.isfinite(self.q[mask].sum()):
                raise OverflowError("the Q values are no longer finite; is the fee too large?")
