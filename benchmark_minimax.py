
import time
import numpy as np

from connect6_ppo import Connect6Env
from connect6_minimax import MinimaxAgent


def has_six(board, row, col, player):
    size = board.shape[0]

    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1

        for direction in (1, -1):
            r = row + direction * dr
            c = col + direction * dc

            while 0 <= r < size and 0 <= c < size and board[r, c] == player:
                count += 1
                r += direction * dr
                c += direction * dc

        if count >= 6:
            return True

    return False


def create_position(game, stones, rng):
    placed = 0
    attempts = 0

    while placed < stones and attempts < 10000:
        attempts += 1
        row = int(rng.integers(0, 19))
        col = int(rng.integers(0, 19))

        if game.board[row, col] != 0:
            continue

        player = 1 if placed % 2 == 0 else -1
        game.board[row, col] = player

        if has_six(game.board, row, col, player):
            game.board[row, col] = 0
            continue

        placed += 1

    if placed != stones:
        raise RuntimeError("Could not generate a valid board.")

    return game


def benchmark():
    agent = MinimaxAgent(
        depth=2,
        radius=2,
        max_candidates=12,
        time_limit=3.0
    )

    densities = [0, 20, 60, 100]
    rng = np.random.default_rng(42)

    print("\nMINIMAX PERFORMANCE BENCHMARK")
    print("-" * 75)

    for stones in densities:
        game = Connect6Env(size=19, win_len=6)
        create_position(game, stones, rng)

        start = time.perf_counter()
        move = agent(game)
        elapsed = time.perf_counter() - start

        stats = agent.get_stats()

        print(f"Occupied cells: {stones}")
        print(f"Selected move: {move}")
        print(f"Decision time: {elapsed:.4f}s")
        print(f"Nodes searched: {stats['nodes_searched']}")
        print(f"Completed depth: {stats['completed_depth']}")
        print(f"Alpha-Beta cutoffs: {stats['alpha_beta_cutoffs']}")
        print("-" * 75)


if __name__ == "__main__":
    benchmark()

