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

At inference, `PPOAgent` applies the shared tactical override before using the
learned policy: it takes available wins, completes a win within the current
two-stone turn, and blocks imminent opponent threats. Pass `use_tactics=False`
to evaluate the raw policy separately. PPO update batches also receive a
random board rotation/reflection, with action coordinates and legal masks
transformed together and old action probabilities recomputed before the update.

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

The main notebook's final evaluation cell loads saved AlphaZero and PPO
checkpoints, smoke-tests all three agents, then runs 30 paired 19x19 openings
(60 games per matchup) by default. Minimax and AlphaZero receive the same
200-ms wall-clock cap per decision; PyTorch inference is restricted to one
thread so the CPU agents share a single-core budget. PPO runs under that cap and reports its
actual compute use. Results include paired-opening score differences with a
bootstrap confidence interval, win/draw/loss, mean/p95 latency, budget
utilization, and over-budget move rate. Treat wide intervals as inconclusive.
The evaluation Minimax baseline uses depth-2 iterative deepening and at most
four radius-2 candidate moves per node to stay responsive to that deadline.
AlphaZero MCTS applies tactical selection at every expanded node, uses the
same radius-restricted candidate set for training and search, and can warm-start
from validated replay examples. `python evaluate_models.py --smoke-only`
checks the three agents without starting the tournament. Use
`--positions N --compute-budget-s S` to configure the evaluation.

## Minimax with Alpha-Beta Pruning

### Overview

A Minimax agent was implemented for the 19x19 Connect Six game. The agent uses Alpha-Beta pruning to reduce the number of game states explored while searching for strong moves.

### Features

- **Minimax search:** Evaluates possible moves from the perspective of the current player.
- **Alpha-Beta pruning:** Avoids exploring branches that cannot improve the current decision.
- **Iterative deepening:** Searches progressively deeper and retains the best move from the deepest completed search.
- **Transposition table:** Stores previously evaluated positions to avoid repeated computation.
- **Move ordering:** Prioritizes promising tactical moves.
- **Heuristic evaluation:** Evaluates six-cell patterns, including potential winning opportunities and opponent threats.
- **Candidate move reduction:** Limits the search to relevant positions near existing stones.
- **Time limit:** Uses a configurable search time limit.

### Implementation

The implementation is in `connect6_minimax.py`.

The agent returns one coordinate `(row, col)` per call and supports the game's two-stone turn structure.

Default configuration:
- Search depth: 2
- Candidate radius: 2
- Maximum candidates: 12
- Search time limit: 3 seconds

### Testing

Run the Minimax tests using:

```bash
python -m pytest tests/test_connect6_minimax.py -v
```

Five tests were implemented and passed:
- Opening move
- Immediate winning move
- Defensive blocking move
- Two-stone turn handling
- Valid move selection on a populated board

### Performance Benchmark

Run the benchmark using:

```bash
python benchmark_minimax.py
```

The benchmark evaluates synthetic 19x19 board positions with different numbers of occupied cells.

| Occupied cells | Decision time | Completed depth | Alpha-Beta cutoffs |
|---:|---:|---:|---:|
| 0 | 0.38s | 2 | 0 |
| 20 | 3.19s | 1 | 0 |
| 60 | 3.16s | 1 | 0 |
| 100 | 3.11s | 1 | 6 |

These results measure computational performance on synthetic positions, not competitive playing strength. The agent retains the best move from the deepest fully completed search when its time limit is reached.