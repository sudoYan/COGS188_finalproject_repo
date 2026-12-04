# Connect-Six AI

This project compares search-based and reinforcement-learning agents for
Connect-Six. The main experiment notebook is
[`FinalProject_Connectsix.ipynb`](./FinalProject_Connectsix.ipynb).

## Model-free PPO

[`connect6_ppo.py`](./connect6_ppo.py) contains a standalone Connect-Six
environment, a convolutional actor-critic, self-play rollout collection,
player-perspective-aware generalized advantage estimation (GAE), clipped PPO
updates, evaluation against an opponent, and checkpoint helpers. Each action
places one stone; value and advantage signs are flipped when control passes to
the opponent. PPO does not use MCTS or the replay dataset.

Install NumPy and PyTorch if they are not already available, then train:

```python
from connect6_ppo import PPOAgent, evaluate_ppo, train_ppo

model, log = train_ppo(
    board_size=19,
    win_len=6,
    updates=100,
    episodes_per_update=8,
    checkpoint_path="checkpoints/connect6_ppo.pt",
)
agent = PPOAgent(model)
print(evaluate_ppo(agent, games=20, board_size=19, win_len=6))
```

For quick experiments, use a smaller board (for example `board_size=9`,
`win_len=6`) and fewer updates. Training is self-play from initialized weights;
increase the number of updates and episodes for a meaningful strength
comparison. `action_radius=2` restricts candidate actions to empty cells within
two squares of a stone (the opening is restricted to the center); use
`action_radius=None` to consider every empty cell. The callable `PPOAgent`
accepts the notebook's game object and can be passed directly to `play_match`.

The training log records policy loss, value loss, entropy, average game length,
and periodic win rate against random. Use held-out matches with colors
alternated when comparing PPO to AlphaZero/MCTS, and report both win rate and
decision time. In the main notebook, pass the existing `az_bot` as
`opponent=evaluate_ppo(..., opponent=az_bot)` to measure PPO against AlphaZero
on the same board with alternating colors.
