"""Shared one-stone tactical move selection for Connect Six agents."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def _winning_windows(size: int, win_len: int) -> np.ndarray:
    windows = []
    for row in range(size):
        for col in range(size):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_row = row + (win_len - 1) * dr
                end_col = col + (win_len - 1) * dc
                if 0 <= end_row < size and 0 <= end_col < size:
                    windows.append(
                        [
                            (row + offset * dr) * size + col + offset * dc
                            for offset in range(win_len)
                        ]
                    )
    return np.asarray(windows, dtype=np.intp)


def tactical_move(game: object) -> tuple[int, int] | None:
    """Win now, finish a win this turn, or block an imminent opponent threat."""
    if game.is_over:
        return None

    size, win_len = game.size, game.win_len
    windows = _winning_windows(size, win_len)
    lines = np.asarray(game.board).reshape(-1)[windows]
    player = game.current_player
    own = (lines == player).sum(axis=1)
    opponent = (lines == -player).sum(axis=1)
    stones_left = game.stones_needed_this_turn - game.stones_placed_this_turn

    winning = np.flatnonzero(
        (opponent == 0) & (own >= win_len - stones_left)
    )
    if winning.size:
        winning_lines = windows[winning]
        winning_empty = lines[winning] == 0
        scores = np.bincount(
            winning_lines[winning_empty],
            minlength=size * size,
        )
        return divmod(int(scores.argmax()), size)

    threats = np.flatnonzero((own == 0) & (opponent >= win_len - 2))
    if threats.size:
        threat_lines = windows[threats]
        threat_empty = lines[threats] == 0
        weights = np.repeat(opponent[threats], threat_empty.sum(axis=1))
        scores = np.bincount(
            threat_lines[threat_empty],
            weights=weights,
            minlength=size * size,
        )
        return divmod(int(scores.argmax()), size)

    return None


__all__ = ["tactical_move"]
