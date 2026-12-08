import numpy as np

from connect6_replay import load_alphazero_replay


def test_replay_loader_projects_targets_to_search_moves_and_preserves_turn_plane(tmp_path):
    boards = np.zeros((3, 3, 7, 7), dtype=np.uint8)
    boards[:, 2] = 1
    boards[1:, 2, 3, 3] = 0
    boards[1:, 0, 3, 3] = 1

    policies = np.zeros((3, 49), dtype=np.float32)
    policies[0, 24] = 1
    policies[1, 25] = 0.9
    policies[1, 0] = 0.1
    policies[2, 0] = 1
    path = tmp_path / "replay.npz"
    np.savez(
        path,
        boards=boards,
        first_actions=np.array([-1, 24, 24], dtype=np.int16),
        policies=policies,
        outcomes=np.array([1, -1, 1], dtype=np.float32),
    )

    examples, stats = load_alphazero_replay(path, radius=1, min_policy_mass=0.8)

    assert len(examples) == 2
    assert stats == {
        "total_examples": 3,
        "used_examples": 2,
        "filtered_examples": 1,
        "mean_candidate_policy_mass": 0.6333333253860474,
    }
    state, policy, outcome = examples[1]
    assert state.shape == (4, 7, 7)
    assert state[3, 3, 3] == 1
    assert np.isclose(policy.sum(), 1)
    assert policy.reshape(7, 7)[3, 4] == 1
    assert outcome == -1


def test_replay_loader_rejects_malformed_board_planes(tmp_path):
    boards = np.zeros((1, 3, 5, 5), dtype=np.uint8)
    boards[:, 2] = 1
    boards[0, 0, 0, 0] = 1
    policies = np.zeros((1, 25), dtype=np.float32)
    policies[0, 0] = 1
    path = tmp_path / "invalid.npz"
    np.savez(
        path,
        boards=boards,
        first_actions=np.array([-1]),
        policies=policies,
        outcomes=np.array([1], dtype=np.float32),
    )

    with np.testing.assert_raises_regex(ValueError, "exactly one"):
        load_alphazero_replay(path)
