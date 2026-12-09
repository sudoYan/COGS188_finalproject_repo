import argparse
import json
import random
import time
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from connect6_minimax import MinimaxAgent
from connect6_ppo import PPOAgent, load_ppo_checkpoint
from connect6_tactics import tactical_move


ROOT = Path(__file__).resolve().parent


def load_notebook_agents():
    """Load AlphaZero definitions by content, without running training cells."""
    notebook = json.loads((ROOT / "FinalProject_Connectsix.ipynb").read_text())
    code = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]
    required = (
        "class ConnectGame:",
        'if not hasattr(ConnectGame, "_az_patched"):',
        "class PolicyValueNet(nn.Module):",
        "class MCTS:",
        "class AlphaZeroBot:",
    )
    for marker in required:
        matches = [source for source in code if marker in source]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one notebook cell containing {marker!r}; found {len(matches)}"
            )
        exec(matches[0], globals())


load_notebook_agents()


def load_bots(compute_budget_s=0.20):
    if compute_budget_s <= 0:
        raise ValueError("compute_budget_s must be positive")
    torch.set_num_threads(1)
    device = torch.device("cpu")

    # Minimax
    minimax_bot = MinimaxAgent(
        depth=2,
        radius=2,
        max_candidates=4,
        time_limit=compute_budget_s
    )

    # AlphaZero
    az_net = PolicyValueNet(
        in_ch=4,
        ch=64,
        blocks=4
    ).to(device)

    az_checkpoint = torch.load(
        ROOT / "az_connect6_19.pt",
        map_location=device,
        weights_only=True
    )

    az_net.load_state_dict(az_checkpoint)
    az_net.eval()

    az_bot = AlphaZeroBot(
        az_net,
        sims=100_000,
        radius=2,
        time_limit=compute_budget_s
    )

    # PPO
    ppo_model = load_ppo_checkpoint(
        ROOT / "checkpoints/connect6_ppo.pt",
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


def paired_score_interval(
    opening_score_differences,
    n_bootstrap=10_000,
    seed=20261208,
):
    differences = np.asarray(opening_score_differences, dtype=np.float64)
    if differences.ndim != 1 or differences.size < 2:
        raise ValueError("at least two paired opening score differences are required")
    if not np.isfinite(differences).all():
        raise ValueError("paired score differences must be finite")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    rng = np.random.default_rng(seed)
    samples = rng.choice(
        differences,
        size=(n_bootstrap, differences.size),
        replace=True,
    ).mean(axis=1)
    return float(differences.mean()), [
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    ]


def tracked_arena(
    bot_a,
    bot_b,
    openings,
    matchup_name,
    compute_budget_s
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

            a_times.extend(
                move["decision_time_s"]
                for move in record["moves_after_opening"]
                if move["player"] == "A"
            )
            b_times.extend(
                move["decision_time_s"]
                for move in record["moves_after_opening"]
                if move["player"] == "B"
            )
            game_lengths.append(record["total_turns"])

            print(
                f"Game {game_number}/{2 * len(openings)}: "
                f"Winner={record['winner']}, "
                f"A color={a_color}, "
                f"turns={record['total_turns']}",
                flush=True
            )

    n_games = len(game_records)

    paired_score_differences = []
    for opening in openings:
        pair = [
            record
            for record in game_records
            if record["opening_position"] == opening["position_id"]
        ]
        if len(pair) != 2 or {record["A_color"] for record in pair} != {1, -1}:
            raise RuntimeError("Each opening must have one game per color assignment")
        score_a = [
            1.0 if record["winner"] == "A"
            else 0.0 if record["winner"] == "B"
            else 0.5
            for record in pair
        ]
        paired_score_differences.append(
            float(np.mean(2.0 * np.asarray(score_a) - 1.0))
        )

    score_difference, score_difference_ci = paired_score_interval(
        paired_score_differences
    )

    actual_times = np.asarray(a_times + b_times, dtype=np.float64)
    a_times_array = np.asarray(a_times, dtype=np.float64)
    b_times_array = np.asarray(b_times, dtype=np.float64)
    return {
        "games": n_games,
        "opening_positions": len(openings),
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_win_rate_%": 100 * a_wins / n_games,
        "b_win_rate_%": 100 * b_wins / n_games,
        "draw_rate_%": 100 * draws / n_games,
        "a_score_rate_%": 100 * (a_wins + 0.5 * draws) / n_games,
        "b_score_rate_%": 100 * (b_wins + 0.5 * draws) / n_games,
        "paired_score_difference_a_minus_b": score_difference,
        "paired_score_difference_95_ci": score_difference_ci,
        "a_avg_decision_time_s": float(np.mean(a_times)),
        "b_avg_decision_time_s": float(np.mean(b_times)),
        "a_p95_decision_time_s": float(np.percentile(a_times, 95)),
        "b_p95_decision_time_s": float(np.percentile(b_times, 95)),
        "a_compute_budget_utilization_%": 100 * float(np.mean(a_times)) / compute_budget_s,
        "b_compute_budget_utilization_%": 100 * float(np.mean(b_times)) / compute_budget_s,
        "a_moves_over_budget_%": 100 * float(np.mean(a_times_array > compute_budget_s)),
        "b_moves_over_budget_%": 100 * float(np.mean(b_times_array > compute_budget_s)),
        "moves_over_budget_%": 100 * float(np.mean(actual_times > compute_budget_s)),
        "avg_game_length_turns": float(np.mean(game_lengths)),
        "individual_games": game_records
    }


def run_evaluation(
    minimax_bot,
    az_bot,
    ppo_bot,
    n_positions=30,
    compute_budget_s=0.20,
):
    if n_positions < 2:
        raise ValueError("n_positions must be at least 2 for paired uncertainty estimates")
    if compute_budget_s <= 0:
        raise ValueError("compute_budget_s must be positive")

    minimax_bot.time_limit = compute_budget_s
    az_bot.mcts.time_limit = compute_budget_s
    az_bot.mcts.sims = 100_000

    # Generate one shared set of opening positions.
    openings = generate_opening_positions(
        n_positions=n_positions,
        size=19,
        win_len=6,
        opening_stones=9,
        seed=20261208
    )

    results = {
        "evaluation_settings": {
            "board_size": 19,
            "win_length": 6,
            "opening_positions": n_positions,
            "games_per_matchup": 2 * n_positions,
            "opening_stones": 9,
            "opening_seed": 20261208,
            "color_swapping": True,
            "per_move_compute_budget_s": compute_budget_s,
            "compute_budget_type": "wall-clock CPU time per action",
            "pytorch_cpu_threads": torch.get_num_threads(),
            "paired_opening_count": n_positions,
            "paired_bootstrap_replicates": 10_000,
            "paired_bootstrap_seed": 20261208,
            "agents": {
                "Minimax": {
                    "depth": minimax_bot.max_depth,
                    "time_limit_s": minimax_bot.time_limit,
                    "max_candidates": minimax_bot.max_candidates
                },
                "AlphaZero": {
                    "mcts_simulations": az_bot.mcts.sims,
                    "time_limit_s": az_bot.mcts.time_limit,
                    "candidate_radius": az_bot.mcts.evaluator.radius
                },
                "PPO": {
                    "action_radius": ppo_bot.action_radius,
                    "tactical_override": ppo_bot.use_tactics
                }
            }
        },
        "matchups": {}
    }

    matchups = {
        "Minimax vs AlphaZero": (minimax_bot, az_bot),
        "Minimax vs PPO": (minimax_bot, ppo_bot),
        "AlphaZero vs PPO": (az_bot, ppo_bot),
    }

    for name, (bot_a, bot_b) in matchups.items():
        print(f"\n{'=' * 45}")
        print(f"Running {name}: {2 * n_positions} games")
        print(f"{'=' * 45}", flush=True)

        result = tracked_arena(
            bot_a,
            bot_b,
            openings,
            name,
            compute_budget_s
        )

        results["matchups"][name] = result

        print(f"\nResults for {name}")
        print(f"Minimax wins: {result['a_wins']}")
        print(f"Opponent wins: {result['b_wins']}")
        print(f"Draws: {result['draws']}")
        print(f"Minimax win rate: {result['a_win_rate_%']:.1f}%")
        print(f"Opponent win rate: {result['b_win_rate_%']:.1f}%")
        print(
            f"Paired score difference (Minimax - opponent): "
            f"{result['paired_score_difference_a_minus_b']:+.3f} "
            f"[95% CI {result['paired_score_difference_95_ci'][0]:+.3f}, "
            f"{result['paired_score_difference_95_ci'][1]:+.3f}]"
        )
        print(
            f"Minimax decision time: "
            f"{result['a_avg_decision_time_s']:.3f}s"
        )
        print(
            f"Opponent decision time: "
            f"{result['b_avg_decision_time_s']:.3f}s"
        )
        print(
            f"Decision-time p95 Minimax/opponent: "
            f"{result['a_p95_decision_time_s']:.3f}s / "
            f"{result['b_p95_decision_time_s']:.3f}s"
        )
        print(
            f"Average budget used Minimax/opponent: "
            f"{result['a_compute_budget_utilization_%']:.1f}% / "
            f"{result['b_compute_budget_utilization_%']:.1f}%"
        )
        print(
            f"Moves exceeding budget Minimax/opponent: "
            f"{result['a_moves_over_budget_%']:.1f}% / "
            f"{result['b_moves_over_budget_%']:.1f}%"
        )
        print(
            f"Average game length: "
            f"{result['avg_game_length_turns']:.1f} turns"
        )

        # Save after each completed matchup.
        with (ROOT / "minimax_evaluation_results.json").open("w") as f:
            json.dump(results, f, indent=4)

        print("\nMatchup results saved.", flush=True)

    print("\nAll evaluations completed.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-only",
        action="store_true"
    )
    parser.add_argument("--positions", type=int, default=30)
    parser.add_argument("--compute-budget-s", type=float, default=0.20)

    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    minimax_bot, az_bot, ppo_bot = load_bots(args.compute_budget_s)

    bots = (minimax_bot, az_bot, ppo_bot)

    smoke_test(bots)

    if not args.smoke_only:
        run_evaluation(
            minimax_bot,
            az_bot,
            ppo_bot,
            n_positions=args.positions,
            compute_budget_s=args.compute_budget_s,
        )

