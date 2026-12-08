
import time

from connect6_ppo import Connect6Env
from connect6_minimax import MinimaxAgent


def test_opening_move():
    game = Connect6Env(size=19, win_len=6)
    agent = MinimaxAgent(depth=2)

    move = agent(game)

    assert move in game.get_valid_moves()
    assert move == (9, 9)


def test_immediate_win():
    game = Connect6Env(size=9, win_len=6)
    game.board[4, 0:5] = 1

    agent = MinimaxAgent(depth=2)
    move = agent(game)

    assert move == (4, 5)


def test_defensive_block():
    game = Connect6Env(size=9, win_len=6)
    game.board[4, 0:5] = -1

    agent = MinimaxAgent(depth=2)
    move = agent(game)

    assert move == (4, 5)


def test_two_stone_turn():
    game = Connect6Env(size=9, win_len=6)
    agent = MinimaxAgent(depth=1)

    first_player = game.current_player

    move = agent(game)
    game.play_stone(*move)

    # The opening move is one stone, so the player changes.
    assert game.current_player == -first_player
    assert game.stones_needed_this_turn == 2

    second_player = game.current_player
    move = agent(game)
    game.play_stone(*move)

    # After the first stone of a two-stone turn,
    # the same player must retain control.
    assert game.current_player == second_player
    assert game.stones_placed_this_turn == 1


def test_populated_board():
    game = Connect6Env(size=19, win_len=6)

    game.board[9, 9] = 1
    game.board[9, 10] = -1
    game.board[10, 9] = 1
    game.board[8, 10] = -1

    agent = MinimaxAgent(
        depth=2,
        radius=2,
        max_candidates=12,
        time_limit=3.0
    )

    move = agent(game)

    assert move in game.get_valid_moves()
    assert isinstance(move[0], int)
    assert isinstance(move[1], int)


def test_tiny_budget_returns_legal_fallback_without_finishing_candidate_search():
    game = Connect6Env(size=19, win_len=6)
    game.board[9, 9] = 1
    game.board[9, 10] = -1
    agent = MinimaxAgent(time_limit=1e-6)

    start = time.perf_counter()
    move = agent(game)
    elapsed = time.perf_counter() - start

    assert move in game.get_valid_moves()
    assert elapsed < 0.05
