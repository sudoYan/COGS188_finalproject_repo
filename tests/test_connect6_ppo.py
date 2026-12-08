import numpy as np
import torch

from connect6_ppo import (
    Connect6ActorCritic,
    Connect6Env,
    PPOAgent,
    _augment_ppo_batch,
    compute_gae,
    legal_action_mask,
    load_ppo_checkpoint,
    train_ppo,
)


def test_environment_follows_connect_six_turn_rules_and_rejects_illegal_moves():
    game = Connect6Env(size=7, win_len=4)
    game.play_stone(3, 3)
    assert game.current_player == -1
    assert game.stones_needed_this_turn == 2

    game.play_stone(0, 0)
    assert game.current_player == -1
    assert game.first_stone == (0, 0)
    game.play_stone(0, 1)
    assert game.current_player == 1
    assert game.first_stone is None

    with np.testing.assert_raises(ValueError):
        game.play_stone(-1, 0)


def test_legal_mask_has_only_empty_candidates_and_center_opening():
    game = Connect6Env(size=9, win_len=6)
    mask = legal_action_mask(game, radius=2)
    assert np.flatnonzero(mask).tolist() == [40]

    game.play_stone(4, 4)
    mask = legal_action_mask(game, radius=2).reshape(9, 9)
    assert not mask[4, 4]
    assert mask[2:7, 2:7].any()
    assert not mask[0, 0]


def test_legal_mask_falls_back_to_empty_cells_when_no_nearby_move_remains():
    game = Connect6Env(size=9, win_len=6)
    game.board.fill(1)
    game.board[0, 0] = 0

    assert np.flatnonzero(legal_action_mask(game, radius=2)).tolist() == [0]


def test_ppo_agent_takes_an_immediate_win_before_consulting_its_policy():
    model = Connect6ActorCritic(channels=8, residual_blocks=1)
    game = Connect6Env(size=9, win_len=6)
    game.board[4, :5] = 1

    assert PPOAgent(model, device="cpu")(game) == (4, 5)


def test_ppo_agent_blocks_an_opponent_one_move_win():
    model = Connect6ActorCritic(channels=8, residual_blocks=1)
    game = Connect6Env(size=9, win_len=6)
    game.board[4, :5] = -1

    assert PPOAgent(model, device="cpu")(game) == (4, 5)


def test_ppo_symmetry_augmentation_transforms_state_mask_and_action_together():
    observations = torch.zeros((1, 4, 5, 5))
    observations[0, 0, 1, 2] = 1
    masks = torch.zeros((1, 25), dtype=torch.bool)
    masks[0, 7] = True
    actions = torch.tensor([7])

    augmented, augmented_masks, augmented_actions = _augment_ppo_batch(
        observations, masks, actions, rotations=1, reflect=True
    )

    assert augmented[0, 0, 2, 3] == 1
    assert augmented_actions.tolist() == [13]
    assert augmented_masks[0, 13]


def test_environment_detects_a_win_on_the_placed_stone():
    game = Connect6Env(size=5, win_len=4)
    game.board[2, :3] = 1
    game.current_player = 1
    game.stones_needed_this_turn = 2

    _, winner, done = game.play_stone(2, 3)

    assert done
    assert winner == 1
    assert game.is_over
    with np.testing.assert_raises(ValueError):
        game.play_stone(0, 0)


def test_gae_changes_sign_when_the_opponent_takes_the_next_action():
    rewards = torch.tensor([0.0, 1.0])
    values = torch.zeros(2)
    next_values = torch.zeros(2)
    dones = torch.tensor([False, True])
    same_player = torch.tensor([False, False])

    advantages, returns = compute_gae(
        rewards, values, next_values, dones, same_player, gamma=1.0, gae_lambda=1.0
    )

    torch.testing.assert_close(advantages, torch.tensor([-1.0, 1.0]))
    torch.testing.assert_close(returns, advantages)


def test_ppo_training_runs_updates_and_checkpoint_round_trip(tmp_path):
    model, log = train_ppo(
        board_size=5,
        win_len=4,
        updates=1,
        episodes_per_update=2,
        ppo_epochs=1,
        minibatch_size=32,
        channels=8,
        residual_blocks=1,
        evaluation_interval=1,
        evaluation_games=2,
        checkpoint_path=tmp_path / "ppo.pt",
        seed=3,
        device="cpu",
        verbose=False,
    )

    assert log["update"] == [1.0]
    assert log["evaluation_update"] == [1.0]
    assert len(log["agent_win_rate_vs_random"]) == 1
    assert np.isfinite(log["policy_loss"]).all()
    assert np.isfinite(log["value_loss"]).all()
    assert (tmp_path / "ppo.pt").is_file()

    loaded = load_ppo_checkpoint(tmp_path / "ppo.pt", device="cpu")
    agent = PPOAgent(loaded, device="cpu")
    game = Connect6Env(size=5, win_len=4)
    move = agent(game)
    assert move in game.get_valid_moves()
    with torch.no_grad():
        observation = torch.zeros((1, 4, 5, 5), dtype=torch.float32)
        original_logits, original_value = model(observation)
        loaded_logits, loaded_value = loaded(
            observation
        )
    torch.testing.assert_close(original_logits, loaded_logits)
    torch.testing.assert_close(original_value, loaded_value)
