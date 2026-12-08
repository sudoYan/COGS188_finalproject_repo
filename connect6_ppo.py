"""Model-free PPO for Connect Six.

The policy acts once per stone placement. Values are from the acting player's
perspective, so GAE changes sign whenever control passes to the opponent.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from connect6_tactics import tactical_move


@dataclass(frozen=True)
class PPOConfig:
    board_size: int = 19
    win_len: int = 6
    updates: int = 100
    episodes_per_update: int = 8
    ppo_epochs: int = 4
    minibatch_size: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float = 0.5
    action_radius: int | None = 2
    channels: int = 32
    residual_blocks: int = 2
    evaluation_interval: int = 10
    evaluation_games: int = 10
    seed: int = 7


class Connect6Env:
    """Small standalone environment with the notebook's Connect-Six rules."""

    def __init__(self, size: int = 19, win_len: int = 6) -> None:
        if size < win_len or win_len < 2:
            raise ValueError("size must be at least win_len, and win_len must be >= 2")
        self.size = size
        self.win_len = win_len
        self.reset()

    def reset(self) -> np.ndarray:
        self.board = np.zeros((self.size, self.size), dtype=np.int8)
        self.current_player = 1
        self.turn_count = 1
        self.stones_placed_this_turn = 0
        self.stones_needed_this_turn = 1
        self.is_over = False
        self.winner = 0
        self.first_stone: tuple[int, int] | None = None
        return self.get_canonical_board()

    def get_canonical_board(self) -> np.ndarray:
        return self.board * self.current_player

    def tensor_representation(self) -> np.ndarray:
        player = self.current_player
        return np.stack(
            [
                self.board == player,
                self.board == -player,
                self.board == 0,
            ],
            axis=0,
        ).astype(np.float32)

    def get_valid_moves(self) -> list[tuple[int, int]]:
        if self.is_over:
            return []
        return list(zip(*np.where(self.board == 0)))

    def play_stone(self, row: int, col: int) -> tuple[np.ndarray, int, bool]:
        if (
            self.is_over
            or not (0 <= row < self.size and 0 <= col < self.size)
            or self.board[row, col] != 0
        ):
            raise ValueError(f"Invalid move at ({row}, {col})")

        player = self.current_player
        self.board[row, col] = player
        self.stones_placed_this_turn += 1

        if self._check_win(row, col):
            self.is_over = True
            self.winner = player
            self.first_stone = None
            return self.get_canonical_board(), self.winner, True

        if not np.any(self.board == 0):
            self.is_over = True
            self.winner = 0
            self.first_stone = None
            return self.get_canonical_board(), self.winner, True

        if self.stones_placed_this_turn == self.stones_needed_this_turn:
            self.current_player *= -1
            self.turn_count += 1
            self.stones_placed_this_turn = 0
            self.stones_needed_this_turn = 2
            self.first_stone = None
        else:
            self.first_stone = (row, col)

        return self.get_canonical_board(), 0, False

    def _check_win(self, row: int, col: int) -> bool:
        player = self.board[row, col]
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for direction in (1, -1):
                r, c = row + direction * dr, col + direction * dc
                while (
                    0 <= r < self.size
                    and 0 <= c < self.size
                    and self.board[r, c] == player
                ):
                    count += 1
                    r += direction * dr
                    c += direction * dc
            if count >= self.win_len:
                return True
        return False


def observation_from_game(game: object) -> np.ndarray:
    """Return player-relative stone planes plus the first-stone plane."""
    state = np.asarray(game.tensor_representation(), dtype=np.float32)
    if state.ndim != 3 or state.shape[0] != 3:
        raise ValueError("tensor_representation() must have shape (3, board, board)")

    first_stone_plane = np.zeros((1, state.shape[1], state.shape[2]), dtype=np.float32)
    first_stone = getattr(game, "first_stone", None)
    if first_stone is not None:
        first_stone_plane[0, first_stone[0], first_stone[1]] = 1.0
    return np.concatenate((state, first_stone_plane), axis=0)


def legal_action_mask(game: object, radius: int | None = 2) -> np.ndarray:
    """Mask occupied cells and, by default, prune moves far from existing stones."""
    if radius is not None and radius < 1:
        raise ValueError("radius must be positive or None")

    board = np.asarray(game.board)
    if board.ndim != 2 or board.shape[0] != board.shape[1]:
        raise ValueError("game.board must be a square 2D array")
    empty = board == 0
    if getattr(game, "is_over", False) or not empty.any():
        return np.zeros(board.size, dtype=bool)

    if radius is None:
        return empty.reshape(-1)

    occupied = ~empty
    if not occupied.any():
        mask = np.zeros_like(empty)
        mask[board.shape[0] // 2, board.shape[1] // 2] = True
        return mask.reshape(-1)

    size = board.shape[0]
    padded = np.pad(occupied, radius)
    near_stone = np.zeros_like(empty)
    for row_offset in range(2 * radius + 1):
        for col_offset in range(2 * radius + 1):
            near_stone |= padded[
                row_offset : row_offset + size,
                col_offset : col_offset + size,
            ]
    candidates = empty & near_stone
    return (candidates if candidates.any() else empty).reshape(-1)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.layers(x))


class Connect6ActorCritic(nn.Module):
    """Fully convolutional policy and value model; works on different board sizes."""

    def __init__(
        self, in_channels: int = 4, channels: int = 32, residual_blocks: int = 2
    ) -> None:
        super().__init__()
        if channels < 4:
            raise ValueError("channels must be at least 4")
        self.in_channels = in_channels
        self.channels = channels
        self.residual_blocks = residual_blocks
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            *(ResidualBlock(channels) for _ in range(residual_blocks))
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels // 2, 1, kernel_size=1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Tanh(),
            nn.Linear(channels, 1),
            nn.Tanh(),
        )

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(self.stem(observations))
        logits = self.policy_head(features).flatten(start_dim=1)
        values = self.value_head(features.mean(dim=(2, 3))).squeeze(1)
        return logits, values


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    dones: torch.Tensor,
    same_player: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE while converting the value perspective at player switches."""
    tensors = (values, next_values, dones, same_player)
    if rewards.ndim != 1 or any(t.shape != rewards.shape for t in tensors):
        raise ValueError("GAE inputs must be 1D tensors of the same length")

    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in range(rewards.numel() - 1, -1, -1):
        continuation = 1.0 - dones[index].to(rewards.dtype)
        perspective = torch.where(
            same_player[index],
            rewards.new_tensor(1.0),
            rewards.new_tensor(-1.0),
        )
        delta = (
            rewards[index]
            + gamma * continuation * perspective * next_values[index]
            - values[index]
        )
        last_advantage = (
            delta
            + gamma
            * gae_lambda
            * continuation
            * perspective
            * last_advantage
        )
        advantages[index] = last_advantage
    return advantages, advantages + values


class PPOAgent:
    """Callable bot compatible with the notebook's ``play_match`` function."""

    def __init__(
        self,
        model: Connect6ActorCritic,
        device: str | torch.device | None = None,
        action_radius: int | None = 2,
        use_tactics: bool = True,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.action_radius = action_radius
        self.use_tactics = use_tactics

    @torch.no_grad()
    def __call__(self, game: object) -> tuple[int, int]:
        if self.use_tactics:
            move = tactical_move(game)
            if move is not None:
                return move

        observation = torch.as_tensor(
            observation_from_game(game), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        mask_np = legal_action_mask(game, self.action_radius)
        if not mask_np.any():
            raise ValueError("game has no legal actions")
        mask = torch.as_tensor(mask_np, dtype=torch.bool, device=self.device)
        logits, _ = self.model(observation)
        action = int(logits[0].masked_fill(~mask, -torch.inf).argmax().item())
        size = int(np.asarray(game.board).shape[0])
        return divmod(action, size)


@torch.no_grad()
def _sample_action(
    model: Connect6ActorCritic,
    observation: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
) -> tuple[int, float, float]:
    obs = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
    valid = torch.as_tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
    logits, value = model(obs)
    distribution = Categorical(logits=logits.masked_fill(~valid, -torch.inf))
    action = distribution.sample()
    return (
        int(action.item()),
        float(distribution.log_prob(action).item()),
        float(value.item()),
    )


def _collect_episode(
    model: Connect6ActorCritic,
    game: Connect6Env,
    action_radius: int | None,
    gamma: float,
    gae_lambda: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    observations: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    actions: list[int] = []
    old_log_probs: list[float] = []
    values: list[float] = []
    rewards: list[float] = []
    dones: list[bool] = []
    same_players: list[bool] = []
    next_observations: list[np.ndarray] = []
    winner = 0

    while not game.is_over:
        actor = game.current_player
        observation = observation_from_game(game)
        mask = legal_action_mask(game, action_radius)
        if not mask.any():
            raise RuntimeError("non-terminal game returned no legal actions")
        action, log_prob, value = _sample_action(model, observation, mask, device)
        _, winner, done = game.play_stone(*divmod(action, game.size))

        observations.append(observation)
        masks.append(mask)
        actions.append(action)
        old_log_probs.append(log_prob)
        values.append(value)
        rewards.append(
            0.0 if not done or winner == 0 else (1.0 if winner == actor else -1.0)
        )
        dones.append(done)
        same_players.append(not done and game.current_player == actor)
        next_observations.append(observation_from_game(game))

    with torch.no_grad():
        next_obs = torch.as_tensor(
            np.stack(next_observations), dtype=torch.float32, device=device
        )
        _, next_values = model(next_obs)

    reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
    value_tensor = torch.tensor(values, dtype=torch.float32, device=device)
    advantage, returns = compute_gae(
        reward_tensor,
        value_tensor,
        next_values,
        torch.tensor(dones, dtype=torch.bool, device=device),
        torch.tensor(same_players, dtype=torch.bool, device=device),
        gamma,
        gae_lambda,
    )
    return {
        "observations": torch.as_tensor(
            np.stack(observations), dtype=torch.float32, device=device
        ),
        "masks": torch.as_tensor(np.stack(masks), dtype=torch.bool, device=device),
        "actions": torch.tensor(actions, dtype=torch.long, device=device),
        "old_log_probs": torch.tensor(
            old_log_probs, dtype=torch.float32, device=device
        ),
        "values": value_tensor,
        "advantages": advantage,
        "returns": returns,
        "winner": torch.tensor(winner, dtype=torch.int8),
        "plies": torch.tensor(len(actions), dtype=torch.int32),
    }


def _update_policy(
    model: Connect6ActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    config: PPOConfig,
    device: torch.device,
) -> dict[str, float]:
    count = batch["actions"].shape[0]
    advantages = batch["advantages"]
    if count > 1:
        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )

    observations, masks, actions = _augment_ppo_batch(
        batch["observations"],
        batch["masks"],
        batch["actions"],
        random.randrange(4),
        random.random() < 0.5,
    )
    was_training = model.training
    model.eval()
    with torch.no_grad():
        old_logits, _ = model(observations)
        old_distribution = Categorical(
            logits=old_logits.masked_fill(~masks, -torch.inf)
        )
        old_log_probs = old_distribution.log_prob(actions)
    model.train(was_training)

    totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    updates = 0
    for _ in range(config.ppo_epochs):
        order = torch.randperm(count, device=device)
        for indices in order.split(config.minibatch_size):
            selected_observations = observations[indices]
            selected_masks = masks[indices]
            if not selected_masks.any(dim=1).all():
                raise RuntimeError("PPO batch contains a state with no legal action")
            logits, values = model(selected_observations)
            distribution = Categorical(
                logits=logits.masked_fill(~selected_masks, -torch.inf)
            )
            new_log_probs = distribution.log_prob(actions[indices])
            ratio = (new_log_probs - old_log_probs[indices]).exp()
            selected_advantages = advantages[indices]
            unclipped = ratio * selected_advantages
            clipped = ratio.clamp(
                1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon
            ) * selected_advantages
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = F.mse_loss(values, batch["returns"][indices])
            entropy = distribution.entropy().mean()
            loss = (
                policy_loss
                + config.value_coefficient * value_loss
                - config.entropy_coefficient * entropy
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

            totals["policy_loss"] += float(policy_loss.detach().item())
            totals["value_loss"] += float(value_loss.detach().item())
            totals["entropy"] += float(entropy.detach().item())
            updates += 1

    return {name: value / updates for name, value in totals.items()}


def _augment_ppo_batch(
    observations: torch.Tensor,
    masks: torch.Tensor,
    actions: torch.Tensor,
    rotations: int,
    reflect: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply one board symmetry consistently to states, masks, and actions."""
    size = observations.shape[-1]

    def transform(planes: torch.Tensor) -> torch.Tensor:
        transformed = torch.rot90(planes, rotations, dims=(-2, -1))
        return torch.flip(transformed, dims=(-1,)) if reflect else transformed

    action_planes = F.one_hot(actions, num_classes=size * size).reshape(
        -1, 1, size, size
    )
    transformed_observations = transform(observations)
    transformed_masks = transform(masks.reshape(-1, 1, size, size)).flatten(1)
    transformed_actions = transform(action_planes).flatten(1).argmax(dim=1)
    return transformed_observations, transformed_masks, transformed_actions


def random_bot(game: object) -> tuple[int, int]:
    moves = game.get_valid_moves()
    if not moves:
        raise ValueError("game has no legal actions")
    return random.choice(moves)


def evaluate_ppo(
    agent: Callable[[object], tuple[int, int]],
    games: int = 20,
    board_size: int = 9,
    win_len: int = 6,
    opponent: Callable[[object], tuple[int, int]] = random_bot,
) -> dict[str, float]:
    """Evaluate the policy against an opponent, alternating player colors."""
    if games < 1:
        raise ValueError("games must be positive")
    agent_wins = opponent_wins = draws = total_plies = 0
    agent_times: list[float] = []

    for index in range(games):
        game = Connect6Env(board_size, win_len)
        agent_player = 1 if index % 2 == 0 else -1
        while not game.is_over:
            bot = agent if game.current_player == agent_player else opponent
            started = time.perf_counter()
            move = bot(game)
            elapsed = time.perf_counter() - started
            if game.current_player == agent_player:
                agent_times.append(elapsed)
            game.play_stone(*move)
            total_plies += 1
        if game.winner == 0:
            draws += 1
        elif game.winner == agent_player:
            agent_wins += 1
        else:
            opponent_wins += 1

    return {
        "agent_win_rate": agent_wins / games,
        "opponent_win_rate": opponent_wins / games,
        "draw_rate": draws / games,
        "avg_agent_decision_seconds": float(np.mean(agent_times)),
        "avg_game_stones": total_plies / games,
    }


def save_ppo_checkpoint(
    model: Connect6ActorCritic,
    path: str | Path,
    optimizer: torch.optim.Optimizer | None = None,
    update: int | None = None,
) -> None:
    checkpoint: dict[str, object] = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "in_channels": model.in_channels,
            "channels": model.channels,
            "residual_blocks": model.residual_blocks,
        },
        "update": update,
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)


def load_ppo_checkpoint(
    path: str | Path, device: str | torch.device | None = None
) -> Connect6ActorCritic:
    target_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(path, map_location=target_device, weights_only=True)
    model = Connect6ActorCritic(**checkpoint["model_config"]).to(target_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def train_ppo(
    board_size: int = 19,
    win_len: int = 6,
    updates: int = 100,
    episodes_per_update: int = 8,
    ppo_epochs: int = 4,
    minibatch_size: int = 256,
    learning_rate: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_epsilon: float = 0.2,
    value_coefficient: float = 0.5,
    entropy_coefficient: float = 0.01,
    max_grad_norm: float = 0.5,
    action_radius: int | None = 2,
    channels: int = 32,
    residual_blocks: int = 2,
    evaluation_interval: int = 10,
    evaluation_games: int = 10,
    checkpoint_path: str | Path | None = "checkpoints/connect6_ppo.pt",
    seed: int = 7,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> tuple[Connect6ActorCritic, dict[str, list[float]]]:
    """Train a shared self-play actor-critic with clipped PPO updates."""
    if board_size < win_len or win_len < 2:
        raise ValueError("board_size must be at least win_len, and win_len >= 2")
    if updates < 1 or episodes_per_update < 1 or ppo_epochs < 1:
        raise ValueError("updates, episodes_per_update, and ppo_epochs must be positive")
    if minibatch_size < 1 or learning_rate <= 0:
        raise ValueError("minibatch_size and learning_rate must be positive")
    if evaluation_interval < 0 or evaluation_games < 1:
        raise ValueError("evaluation_interval must be >= 0 and evaluation_games positive")
    if action_radius is not None and action_radius < 1:
        raise ValueError("action_radius must be positive or None")
    if not 0.0 <= gamma <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gamma and gae_lambda must be between 0 and 1")
    if not 0.0 < clip_epsilon < 1.0 or max_grad_norm <= 0:
        raise ValueError("clip_epsilon must be in (0, 1) and max_grad_norm positive")
    if channels < 4 or residual_blocks < 0:
        raise ValueError("channels must be >= 4 and residual_blocks must be non-negative")

    config = PPOConfig(
        board_size=board_size,
        win_len=win_len,
        updates=updates,
        episodes_per_update=episodes_per_update,
        ppo_epochs=ppo_epochs,
        minibatch_size=minibatch_size,
        learning_rate=learning_rate,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_epsilon=clip_epsilon,
        value_coefficient=value_coefficient,
        entropy_coefficient=entropy_coefficient,
        max_grad_norm=max_grad_norm,
        action_radius=action_radius,
        channels=channels,
        residual_blocks=residual_blocks,
        evaluation_interval=evaluation_interval,
        evaluation_games=evaluation_games,
        seed=seed,
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    target_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = Connect6ActorCritic(
        channels=channels, residual_blocks=residual_blocks
    ).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    agent = PPOAgent(model, target_device, action_radius)
    log: dict[str, list[float]] = {
        "update": [],
        "evaluation_update": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "avg_game_stones": [],
        "agent_win_rate_vs_random": [],
    }

    for update in range(1, updates + 1):
        started = time.perf_counter()
        episodes = [
            _collect_episode(
                model,
                Connect6Env(board_size, win_len),
                action_radius,
                gamma,
                gae_lambda,
                target_device,
            )
            for _ in range(episodes_per_update)
        ]
        batch = {
            key: torch.cat([episode[key] for episode in episodes]).to(target_device)
            for key in ("observations", "masks", "actions", "old_log_probs", "advantages", "returns")
        }
        losses = _update_policy(model, optimizer, batch, config, target_device)
        log["update"].append(float(update))
        for name in ("policy_loss", "value_loss", "entropy"):
            log[name].append(losses[name])
        avg_stones = float(np.mean([int(episode["plies"].item()) for episode in episodes]))
        log["avg_game_stones"].append(avg_stones)

        should_evaluate = (
            evaluation_interval > 0
            and (update % evaluation_interval == 0 or update == updates)
        )
        if should_evaluate:
            metrics = evaluate_ppo(
                agent,
                games=evaluation_games,
                board_size=board_size,
                win_len=win_len,
            )
            log["evaluation_update"].append(float(update))
            log["agent_win_rate_vs_random"].append(metrics["agent_win_rate"])
            if verbose:
                print(
                    f"update {update:4d} | policy {losses['policy_loss']:.3f} "
                    f"value {losses['value_loss']:.3f} entropy {losses['entropy']:.3f} "
                    f"| vs random {metrics['agent_win_rate']:.0%} "
                    f"| {time.perf_counter() - started:.1f}s"
                )
        elif verbose:
            print(
                f"update {update:4d} | policy {losses['policy_loss']:.3f} "
                f"value {losses['value_loss']:.3f} entropy {losses['entropy']:.3f} "
                f"| avg stones {avg_stones:.1f} "
                f"| {time.perf_counter() - started:.1f}s"
            )

    if checkpoint_path is not None:
        save_ppo_checkpoint(model, checkpoint_path, optimizer, updates)
    model.eval()
    return model, log


__all__ = [
    "Connect6ActorCritic",
    "Connect6Env",
    "PPOAgent",
    "PPOConfig",
    "compute_gae",
    "evaluate_ppo",
    "legal_action_mask",
    "load_ppo_checkpoint",
    "observation_from_game",
    "random_bot",
    "save_ppo_checkpoint",
    "train_ppo",
]
