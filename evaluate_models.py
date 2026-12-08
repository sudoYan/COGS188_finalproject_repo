import argparse
import json
import random
import time
import math
import copy
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from connect6_minimax import MinimaxAgent
from connect6_ppo import PPOAgent, load_ppo_checkpoint


# Load the original game and AlphaZero implementation
# from the notebook without executing training cells.
notebook = json.loads(Path("FinalProject_Connectsix.ipynb").read_text())

for cell_id in [5, 13, 15, 17, 21, 24]:
    source = notebook["cells"][cell_id]["source"]
    if isinstance(source, list):
        source = "".join(source)
    exec(source, globals())


def load_bots():
    device = torch.device("cpu")

    # Minimax
    minimax_bot = MinimaxAgent(
        depth=2,
        radius=2,
        max_candidates=12,
        time_limit=3.0
    )

    # AlphaZero
    az_net = PolicyValueNet(
        in_ch=4,
        ch=64,
        blocks=4
    ).to(device)

    az_checkpoint = torch.load(
        "az_connect6_19.pt",
        map_location=device,
        weights_only=True
    )

    az_net.load_state_dict(az_checkpoint)
    az_net.eval()

    az_bot = AlphaZeroBot(
        az_net,
        sims=200,
        radius=2
    )

    # PPO
    ppo_model = load_ppo_checkpoint(
        "checkpoints/connect6_ppo.pt",
        device=device
    )

    ppo_bot = PPOAgent(
        ppo_model,
        device=device,
        action_radius=2
    )

    return minimax_bot, az_bot, ppo_bot


def smoke_test(bots):
    names = ["Minimax", "AlphaZero", "PPO"]

    print("\nTesting all three models on a 19x19 board...")

    for name, bot in zip(names, bots):
        game = ConnectGame(size=19, win_len=6)

        start = time.perf_counter()
        move = bot(game)
        elapsed = time.perf_counter() - start

        if not isinstance(move, (tuple, list)) or len(move) != 2:
            raise ValueError(f"{name} returned an invalid move: {move}")

        row, col = int(move[0]), int(move[1])

        if not (0 <= row < 19 and 0 <= col < 19):
            raise ValueError(f"{name} returned an out-of-bounds move: {move}")

        if game.board[row, col] != 0:
            raise ValueError(f"{name} selected an occupied cell: {move}")

        print(
            f"{name}: move={move}, "
            f"decision time={elapsed:.3f}s"
        )

    print("\nAll three models passed the smoke test.")


def generate_opening_positions(
    n_positions=5,
    size=19,
    win_len=6,
    opening_stones=9,
    seed=20261208
):
    """
    Generate distinct legal opening positions.

    Each opening contains 9 stones:
    - First player places 1 stone.
    - Each player then completes 4 two-stone turns.

    Positions are generated using legal candidate cells near
    existing stones. Any opening that produces a win is rejected.
    """

    rng = np.random.default_rng(seed)
    openings = []

    for position_id in range(n_positions):
        generated = False

        for attempt in range(100):
            game = ConnectGame(size=size, win_len=win_len)
            opening_moves = []

            for _ in range(opening_stones):
                candidates = np.argwhere(candidate_mask(game, radius=2))

                if len(candidates) == 0:
                    break

                selected = candidates[
                    rng.integers(len(candidates))
                ]

                row, col = int(selected[0]), int(selected[1])

                game.play_stone(row, col)
                opening_moves.append([row, col])

                if game.is_over:
                    break

            if (
                len(opening_moves) == opening_stones
                and not game.is_over
                and game.stones_placed_this_turn == 0
            ):
                openings.append({
                    "position_id": position_id + 1,
                    "game_state": clone_game(game),
                    "opening_moves": opening_moves,
                    "opening_turn_count": game.turn_count,
                    "starting_player": game.current_player
                })

                generated = True
                break

        if not generated:
            raise RuntimeError(
                f"Could not generate opening position {position_id + 1}"
            )

    # Make sure no two generated opening sequences are identical.
    sequences = [
        tuple(tuple(move) for move in opening["opening_moves"])
        for opening in openings
    ]

    if len(set(sequences)) != len(sequences):
        raise RuntimeError("Duplicate opening positions were generated.")

    print(f"\nGenerated {len(openings)} distinct opening positions.")

    return openings


def play_one_game(
    bot_a,
    bot_b,
    opening,
    a_color,
    game_number,
    matchup_name
):
    # Both games in a pair start from the exact same board.
    game = clone_game(opening["game_state"])

    bots = {
        a_color: bot_a,
        -a_color: bot_b
    }

    a_times = []
    b_times = []
    move_history = []

    starting_turn_count = game.turn_count

    while not game.is_over:
        who = game.current_player

        start = time.perf_counter()
        move = bots[who](game)
        elapsed = time.perf_counter() - start

        row, col = int(move[0]), int(move[1])

        if not (0 <= row < game.size and 0 <= col < game.size):
            raise ValueError(f"Invalid move returned: {move}")

        if game.board[row, col] != 0:
            raise ValueError(f"Occupied cell selected: {move}")

        if who == a_color:
            a_times.append(elapsed)
            player = "A"
        else:
            b_times.append(elapsed)
            player = "B"

        move_history.append({
            "player": player,
            "move": [row, col],
            "decision_time_s": elapsed
        })

        game.play_stone(row, col)

    if game.winner == 0:
        winner = "Draw"
    elif game.winner == a_color:
        winner = "A"
    else:
        winner = "B"

    return {
        "game": game_number,
        "matchup": matchup_name,
        "opening_position": opening["position_id"],
        "A_color": a_color,
        "starting_player": opening["starting_player"],
        "winner": winner,
        "total_turns": game.turn_count,
        "turns_after_opening": game.turn_count - starting_turn_count,
        "total_stones_after_opening": len(move_history),
        "opening_moves": opening["opening_moves"],
        "moves_after_opening": move_history,
        "a_avg_decision_time_s": float(np.mean(a_times)) if a_times else 0,
        "b_avg_decision_time_s": float(np.mean(b_times)) if b_times else 0
    }


def tracked_arena(
    bot_a,
    bot_b,
    openings,
    matchup_name
):
    a_wins = 0
    b_wins = 0
    draws = 0

    a_times = []
    b_times = []
    game_lengths = []
    game_records = []

    game_number = 0

    for opening in openings:
        print(
            f"\nOpening position {opening['position_id']}/{len(openings)}",
            flush=True
        )

        # First game: A gets +1, B gets -1.
        # Second game: colors are reversed.
        for a_color in [1, -1]:
            game_number += 1

            record = play_one_game(
                bot_a,
                bot_b,
                opening,
                a_color,
                game_number,
                matchup_name
            )

            game_records.append(record)

            if record["winner"] == "A":
                a_wins += 1
            elif record["winner"] == "B":
                b_wins += 1
            else:
                draws += 1

            a_times.append(record["a_avg_decision_time_s"])
            b_times.append(record["b_avg_decision_time_s"])
            game_lengths.append(record["total_turns"])

            print(
                f"Game {game_number}/10: "
                f"Winner={record['winner']}, "
                f"A color={a_color}, "
                f"turns={record['total_turns']}",
                flush=True
            )

    n_games = len(game_records)

    return {
        "games": n_games,
        "opening_positions": len(openings),
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_win_rate_%": 100 * a_wins / n_games,
        "b_win_rate_%": 100 * b_wins / n_games,
        "draw_rate_%": 100 * draws / n_games,
        "a_avg_decision_time_s": float(np.mean(a_times)),
        "b_avg_decision_time_s": float(np.mean(b_times)),
        "avg_game_length_turns": float(np.mean(game_lengths)),
        "individual_games": game_records
    }


def run_evaluation(minimax_bot, az_bot, ppo_bot):
    # Generate one shared set of opening positions.
    openings = generate_opening_positions(
        n_positions=5,
        size=19,
        win_len=6,
        opening_stones=9,
        seed=20261208
    )

    results = {
        "evaluation_settings": {
            "board_size": 19,
            "win_length": 6,
            "opening_positions": 5,
            "games_per_matchup": 10,
            "opening_stones": 9,
            "opening_seed": 20261208,
            "color_swapping": True
        },
        "matchups": {}
    }

    matchups = {
        "Minimax vs AlphaZero": (minimax_bot, az_bot),
        "Minimax vs PPO": (minimax_bot, ppo_bot)
    }

    for name, (bot_a, bot_b) in matchups.items():
        print(f"\n{'=' * 45}")
        print(f"Running {name}: 10 games")
        print(f"{'=' * 45}", flush=True)

        result = tracked_arena(
            bot_a,
            bot_b,
            openings,
            name
        )

        results["matchups"][name] = result

        print(f"\nResults for {name}")
        print(f"Minimax wins: {result['a_wins']}")
        print(f"Opponent wins: {result['b_wins']}")
        print(f"Draws: {result['draws']}")
        print(f"Minimax win rate: {result['a_win_rate_%']:.1f}%")
        print(f"Opponent win rate: {result['b_win_rate_%']:.1f}%")
        print(
            f"Minimax decision time: "
            f"{result['a_avg_decision_time_s']:.3f}s"
        )
        print(
            f"Opponent decision time: "
            f"{result['b_avg_decision_time_s']:.3f}s"
        )
        print(
            f"Average game length: "
            f"{result['avg_game_length_turns']:.1f} turns"
        )

        # Save after each completed matchup.
        with open("minimax_evaluation_results.json", "w") as f:
            json.dump(results, f, indent=4)

        print("\nMatchup results saved.", flush=True)

    print("\nAll evaluations completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-only",
        action="store_true"
    )

    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    minimax_bot, az_bot, ppo_bot = load_bots()

    bots = (minimax_bot, az_bot, ppo_bot)

    smoke_test(bots)

    if not args.smoke_only:
        run_evaluation(
            minimax_bot,
            az_bot,
            ppo_bot
        )

