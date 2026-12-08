import numpy as np
import time

from evaluate_models import ConnectGame, MCTS, candidate_mask, paired_score_interval


def test_paired_score_interval_bootstraps_opening_level_differences():
    mean, interval = paired_score_interval(
        [0.5, -0.5, 0.0, 0.5, -0.5],
        n_bootstrap=2000,
        seed=17,
    )

    assert mean == 0.0
    assert len(interval) == 2
    assert interval[0] <= mean <= interval[1]
    assert -1.0 <= interval[0] <= interval[1] <= 1.0


def test_paired_score_interval_rejects_too_few_openings():
    with np.testing.assert_raises_regex(ValueError, "at least two"):
        paired_score_interval([0.0])


def test_mcts_returns_prior_policy_when_root_evaluation_uses_budget():
    class SlowEvaluator:
        calls = 0

        def __call__(self, game):
            self.calls += 1
            time.sleep(0.005)
            policy = candidate_mask(game, radius=2).reshape(-1).astype(float)
            policy /= policy.sum()
            return policy, 0.0

    evaluator = SlowEvaluator()
    mcts = MCTS(evaluator, sims=100, time_limit=1e-6)
    policy = mcts.run(ConnectGame(size=7, win_len=6))

    assert evaluator.calls == 1
    assert np.isclose(policy.sum(), 1)
    assert np.count_nonzero(policy) == 1
