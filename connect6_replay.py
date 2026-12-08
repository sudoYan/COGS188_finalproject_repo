"""Validated replay-data preparation for Connect Six AlphaZero training."""

from pathlib import Path

import numpy as np


def _candidate_masks(boards: np.ndarray, radius: int | None) -> np.ndarray:
    occupied = boards[:, 0].astype(bool) | boards[:, 1].astype(bool)
    empty = boards[:, 2].astype(bool)
    if radius is None:
        return empty
    if radius < 1:
        raise ValueError("radius must be positive or None")

    count, size, _ = empty.shape
    padded = np.pad(occupied, ((0, 0), (radius, radius), (radius, radius)))
    nearby = np.zeros_like(occupied)
    for row_offset in range(2 * radius + 1):
        for col_offset in range(2 * radius + 1):
            nearby |= padded[
                :,
                row_offset : row_offset + size,
                col_offset : col_offset + size,
            ]

    candidates = empty & nearby
    no_occupied = ~occupied.reshape(count, -1).any(axis=1)
    candidates[no_occupied] = False
    candidates[no_occupied, size // 2, size // 2] = True
    no_candidates = ~candidates.reshape(count, -1).any(axis=1)
    candidates[no_candidates] = empty[no_candidates]
    return candidates


def load_alphazero_replay(
    path: str | Path,
    radius: int | None = 2,
    min_policy_mass: float = 0.8,
) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], dict[str, float | int]]:
    """Load verified player-relative replay examples and align targets to search.

    Examples whose policy assigns too little mass to the agent's candidate
    moves are excluded; retained policy targets are renormalized over candidates.
    """
    if not 0.0 <= min_policy_mass <= 1.0:
        raise ValueError("min_policy_mass must be between 0 and 1")

    with np.load(path, allow_pickle=False) as archive:
        required = {"boards", "first_actions", "policies", "outcomes"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Replay archive is missing arrays: {sorted(missing)}")
        boards = np.asarray(archive["boards"])
        first_actions = np.asarray(archive["first_actions"])
        policies = np.asarray(archive["policies"], dtype=np.float32)
        outcomes = np.asarray(archive["outcomes"], dtype=np.float32)

    if boards.ndim != 4 or boards.shape[1] != 3 or boards.shape[2] != boards.shape[3]:
        raise ValueError("boards must have shape (N, 3, size, size)")
    count, _, size, _ = boards.shape
    cells = size * size
    if first_actions.shape != (count,) or policies.shape != (count, cells) or outcomes.shape != (count,):
        raise ValueError("Replay arrays have inconsistent sample counts or dimensions")
    if not np.isin(boards, (0, 1)).all():
        raise ValueError("board planes must be binary")
    if np.any(boards[:, 0] + boards[:, 1] + boards[:, 2] != 1):
        raise ValueError("board planes must encode exactly one of player, opponent, or empty")
    if not np.isfinite(policies).all() or np.any(policies < 0):
        raise ValueError("policy targets must be finite and non-negative")
    if not np.allclose(policies.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError("each policy target must sum to 1")
    if not np.isfinite(outcomes).all() or np.any(np.abs(outcomes) > 1):
        raise ValueError("outcomes must be finite values in [-1, 1]")
    if np.any(first_actions < -1) or np.any(first_actions >= cells):
        raise ValueError("first_actions must be -1 or a valid flattened board index")

    occupied = boards[:, 0:2].any(axis=1).reshape(count, cells)
    policy_on_occupied = np.sum(policies * occupied, axis=1)
    if np.any(policy_on_occupied > 1e-6):
        raise ValueError("policy targets assign probability to occupied cells")
    has_first_action = first_actions >= 0
    if np.any(has_first_action):
        rows = np.flatnonzero(has_first_action)
        first_stone = first_actions[rows]
        player_plane = boards[:, 0].reshape(count, cells)
        if not player_plane[rows, first_stone].all():
            raise ValueError("first_actions must identify a stone in the player plane")

    candidate_masks = _candidate_masks(boards, radius).reshape(count, cells)
    candidate_mass = np.sum(policies * candidate_masks, axis=1)
    keep = candidate_mass >= min_policy_mass
    if not keep.any():
        raise ValueError(
            "No replay policies meet min_policy_mass for the selected candidate radius"
        )

    states = np.concatenate(
        (boards.astype(np.float32), np.zeros((count, 1, size, size), dtype=np.float32)),
        axis=1,
    )
    for row in np.flatnonzero(has_first_action):
        states[row, 3].reshape(-1)[first_actions[row]] = 1.0

    filtered_policies = policies[keep] * candidate_masks[keep]
    filtered_policies /= candidate_mass[keep, None]
    examples = [
        (state, policy, float(outcome))
        for state, policy, outcome in zip(
            states[keep], filtered_policies, outcomes[keep]
        )
    ]
    stats: dict[str, float | int] = {
        "total_examples": int(count),
        "used_examples": int(keep.sum()),
        "filtered_examples": int((~keep).sum()),
        "mean_candidate_policy_mass": float(candidate_mass.mean()),
    }
    return examples, stats


__all__ = ["load_alphazero_replay"]
