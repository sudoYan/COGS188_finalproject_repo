# AI Strategies for Connect Six: Comparing Minimax, AlphaZero, and Proximal Policy Optimization

Aryan Dixit  
Madhav Singhvi  
Vishnu Nandurkar

Github Repo: https://github.com/sudoYan/COGS188_finalproject_repo.git

## Abstract

This project compares three artificial intelligence approaches for playing Connect Six: Minimax with Alpha-Beta pruning, AlphaZero with Monte Carlo Tree Search (MCTS), and Proximal Policy Optimization (PPO). Connect Six is a two-player strategy game played on a 19×19 board in which players aim to connect six consecutive stones horizontally, vertically, or diagonally. Because the game has a large action space, selecting strong moves while keeping computation manageable is a central challenge. We implemented the three agents in a shared game environment and evaluated them through paired head-to-head matches against a Minimax baseline. The evaluation used 30 distinct opening positions, with colors swapped to produce 60 games per matchup. We measured win rate, decision time, game length, and additional computational metrics under a 200-millisecond per-move time budget. AlphaZero won 51 of 60 games against Minimax, while PPO won 45 of 60. Both learned agents outperformed the Minimax baseline in these experiments, although the results are limited to the saved checkpoints, opening positions, and evaluation settings used.

## 1. Introduction and Background

Artificial intelligence has been applied to strategy games as a way to study decision-making, search, and learning in environments where the outcome depends on a sequence of actions. Games provide a useful setting for comparing different approaches because they have clear rules, measurable outcomes, and repeated opportunities to evaluate an agent's decisions. However, more complex games can make it difficult for an algorithm to examine every possible future move.

Connect Six is a two-player strategy game introduced by Wu, Huang, and Chang (2005) as a variation of the traditional Gomoku game. It is played on a board where players attempt to connect six or more stones in a straight line horizontally, vertically, or diagonally. The first player places one stone on the opening move. After that, players alternate placing two stones per turn. Although the rules are relatively simple, the game has a large number of possible board configurations and possible moves. This creates a substantial challenge for computer programs that attempt to evaluate future outcomes (Wu et al., 2005).

One common approach to solving strategy games is Minimax search. Minimax evaluates possible future moves by considering the decisions of both players. It assumes that each player will choose actions that improve their own position while reducing the opponent's chances of winning. Alpha-Beta pruning improves Minimax by eliminating branches of the search tree that cannot affect the final decision. However, Connect Six presents a particular challenge because of its large branching factor. Research by Yen et al. (2012) explored ways to improve the efficiency of Connect Six programs through threat-based move generation, bitboard representations, and specialized search strategies. Their work demonstrates the importance of reducing the number of possible moves that need to be evaluated when developing a competitive Connect Six agent.

Another approach to strategy games is Monte Carlo Tree Search (MCTS), which combines tree search with simulations to estimate the potential outcomes of different moves. Rather than exploring every possible continuation equally, MCTS focuses computational resources on promising actions. Browne et al. (2012) describe how MCTS has been applied to complex games, including Go, and discuss several methods for improving its search process.

This approach was further developed through AlphaZero, which combines MCTS with deep neural networks and reinforcement learning. AlphaZero uses a policy network to guide move selection and a value network to estimate the likelihood of winning from a given board position. It improves through self-play, using the results of games to update its networks. Silver et al. (2018) demonstrated the potential of this approach in chess, shogi, and Go.

In addition to search-based approaches, reinforcement learning allows an agent to improve its strategy through repeated interaction with an environment. One method is Proximal Policy Optimization (PPO), introduced by Schulman et al. (2017). PPO uses policy gradient learning to update an agent's decisions while limiting how much its policy changes during each update. This makes it a useful approach to investigate in environments where an agent must learn from its own actions and outcomes.

Based on these approaches, our project compares Minimax with Alpha-Beta pruning, AlphaZero with MCTS, and PPO. The main objective is to understand how effectively these methods play Connect Six and how their strategic performance relates to computational efficiency. In particular, we investigate whether reinforcement-learning-based agents can outperform a search-based baseline while using less decision time.

## 2. Problem Statement and Objectives

The goal of this project is to compare different algorithms for selecting moves in Connect Six while considering both strategic performance and computational efficiency. The problem is challenging because the game has a large action space, and evaluating every possible sequence of moves is computationally expensive.

We use a standard 19×19 Connect Six board with a six-stone victory condition. Each board state represents the positions of the two players' stones and the current player. The board contains 361 cells, with each cell represented as occupied by one player, occupied by the opponent, or empty.

The project focuses on three questions:

1. How well do Minimax, AlphaZero, and PPO perform when playing Connect Six?
2. How much computation time does each algorithm require to select a move?
3. What trade-offs exist between playing strength and computational efficiency?

Minimax with Alpha-Beta pruning serves as the baseline. AlphaZero and PPO are evaluated against this baseline using the same game environment and a standardized evaluation procedure.

## 3. Methods

### 3.1 Game Environment

All three agents operate in a 19×19 Connect Six environment. The environment manages the board state, current player, legal moves, turn structure, and winning conditions. It also records game outcomes and decision times during evaluation.

The opening move consists of one stone, while subsequent turns allow each player to place two stones. A player wins by forming a line of at least six consecutive stones horizontally, vertically, or diagonally.

To make the action space more manageable, the agents use candidate-move restrictions. Rather than considering every empty cell on the board, candidate actions are generally restricted to empty cells within a radius of two squares from existing stones. Tactical checks are also used to identify immediate winning moves and moves that block an opponent's immediate threat.

### 3.2 Minimax with Alpha-Beta Pruning

Minimax is the search-based baseline for this project. It evaluates possible moves by simulating future decisions from the perspective of both players. The algorithm attempts to select the move that maximizes its own evaluation while assuming the opponent will respond with a move that minimizes that evaluation.

The implementation uses Alpha-Beta pruning to reduce the number of branches that need to be explored. It also includes iterative deepening, a transposition table, move ordering, and a heuristic board evaluation function. Iterative deepening searches progressively deeper and retains the best move from the deepest fully completed search. The transposition table stores previously evaluated positions so that repeated states do not need to be searched again.

The heuristic evaluation considers six-cell patterns and potential winning opportunities, including threats created by the opponent. Candidate-move reduction further limits the number of positions considered during search.

For the final tournament, Minimax used depth-2 iterative deepening, a candidate radius of two, and a maximum of four candidate moves per node. Its decision time was limited to 200 milliseconds per action. These settings are specific to the final evaluation and differ from the more permissive default configuration documented for standalone Minimax experiments.

### 3.3 AlphaZero with Monte Carlo Tree Search

AlphaZero combines a neural network with MCTS. The neural network contains a policy component, which estimates promising moves, and a value component, which estimates the expected outcome of a board position. MCTS uses these predictions to guide its search toward promising actions.

The AlphaZero network implemented in the project uses convolutional layers and residual blocks to process the board. This structure preserves the spatial relationships between stones. The policy head produces move scores, while the value head estimates the position's value. Candidate masking restricts the policy to legal moves within the selected search region.

During self-play, MCTS generates move-selection targets based on visit counts. The resulting board states, policy targets, and game outcomes are used to train the network. The training implementation also uses board rotations and reflections to augment examples. Exploration strength, Dirichlet noise, and temperature are varied during self-play to encourage different move choices.

The final evaluation loads the saved AlphaZero checkpoint and uses MCTS with a maximum of 100,000 requested simulations, a candidate radius of two, and a 200-millisecond wall-clock limit per action. The time limit can stop the search before all requested simulations are completed. Tactical move selection is applied during search expansion and before the agent makes its final move.

### 3.4 Proximal Policy Optimization

PPO is the model-free reinforcement-learning approach in this project. Unlike AlphaZero, which uses MCTS to guide move selection, PPO learns a policy directly through interaction with the game environment.

The implementation uses an actor-critic neural network. The actor produces a probability distribution over possible moves, while the critic estimates the value of the current state. The agent collects experience through self-play and uses the resulting rewards to update its policy.

PPO uses a clipped objective to limit how much the policy changes during an update. The implementation also uses generalized advantage estimation (GAE) to estimate the relative value of actions. Because the perspective changes when control passes to the opponent, the value and advantage calculations account for player changes.

The PPO network uses convolutional layers and residual blocks. Its training batches also include board rotations and reflections, with action coordinates and legal-action masks transformed consistently. At inference, the agent applies tactical overrides before using its learned policy. These overrides prioritize immediate winning moves, completing a win within the current two-stone turn, and blocking immediate opponent threats.

The saved PPO model was loaded from the project checkpoint for the final evaluation. The agent used a candidate radius of two and was evaluated under the same 200-millisecond per-action ceiling.

## 4. Experimental Setup

### 4.1 Evaluation Procedure

The final evaluation compared Minimax against AlphaZero and Minimax against PPO. Each matchup used 30 distinct, seeded opening positions. Each opening position was played twice, with the agents switching colors between games. This produced 60 games per matchup and 120 games across the two matchups.

The opening positions were generated on the 19×19 board using legal moves near existing stones. Each opening contained nine stones and was checked to ensure that it had not already produced a win. The same set of opening positions was used for both matchups, allowing the agents to be compared across consistent starting states.

Color swapping was used to reduce the effect of any advantage associated with playing a particular color or moving first. The opening generator used a fixed seed of 20261208, making the opening positions reproducible.

### 4.2 Computational Standards

To make the computational comparison more consistent, Minimax and AlphaZero were given the same 200-millisecond wall-clock CPU time limit per action. PPO was evaluated under the same ceiling, although it was not required to use the entire available budget. PyTorch inference was restricted to one CPU thread.

The 200-millisecond limit represents a shared time ceiling rather than an identical number of operations. The algorithms perform different types of computation, so equal wall-clock limits do not mean that they receive identical search depth or computational work. We therefore report actual decision times and compute-budget utilization alongside playing results.

### 4.3 Evaluation Metrics

We use several metrics to compare the agents.

**Win rate:** Win rate measures the percentage of games won by an agent:

Win rate = (Number of games won / Total games played) × 100

A higher win rate indicates better performance in the evaluated matchups.

**Average decision time:** Average decision time measures the time required by an agent to select an action:

Average decision time = Total decision time / Number of decisions

We also report the 95th-percentile decision time to show how long slower decisions can take.

**Average game length:** Average game length measures the average number of turns required to finish a game:

Average game length = Total turns across games / Number of games

**Compute-budget utilization:** This metric measures the percentage of the available decision-time budget used by an agent on average. A lower value indicates that the agent uses less of the available time.

**Over-budget move rate:** This measures the percentage of decisions that exceed the 200-millisecond time limit. It provides additional information about how consistently an agent stays within the computational constraint.

Finally, we calculate paired score differences across opening positions. Wins receive a score of 1, draws receive 0.5, and losses receive 0. The paired score difference compares Minimax's average score with its opponent's average score across the same opening positions. A bootstrap procedure with 10,000 resamples is used to estimate a 95% confidence interval. Because the two color-swapped games share an opening position, the bootstrap resamples opening pairs rather than treating all games as independent observations.

## 5. Results

### 5.1 Head-to-Head Performance

The final evaluation produced the following results:

| Matchup | Minimax wins | Opponent wins | Draws | Opponent win rate |
|---|---:|---:|---:|---:|
| Minimax vs. AlphaZero | 9 | 51 | 0 | 85.0% |
| Minimax vs. PPO | 15 | 45 | 0 | 75.0% |

AlphaZero won 51 of its 60 games against Minimax, corresponding to an 85% win rate. Minimax won the remaining nine games, and there were no draws. The paired score difference for Minimax relative to AlphaZero was -0.700, with a 95% bootstrap confidence interval from -0.867 to -0.533.

PPO won 45 of its 60 games against Minimax, corresponding to a 75% win rate. Minimax won 15 games, with no draws. The paired score difference for Minimax relative to PPO was -0.500, with a 95% confidence interval from -0.767 to -0.200.

In both matchups, the confidence intervals were below zero, indicating that Minimax scored less than its opponent across the evaluated opening pairs. These results show that both learned agents outperformed the Minimax baseline in this experiment.

### 5.2 Computational Performance

The decision-time results show substantial differences between the three agents.

| Metric | Minimax vs. AlphaZero | AlphaZero | Minimax vs. PPO | PPO |
|---|---:|---:|---:|---:|
| Mean decision time | 0.1984 s | 0.0466 s | 0.1958 s | 0.00033 s |
| 95th-percentile decision time | 0.2013 s | 0.2024 s | 0.2013 s | 0.00115 s |
| Average budget utilization | 99.2% | 23.3% | 97.9% | 0.16% |
| Over-budget move rate | 97.9% | 22.9% | 95.8% | 0.0% |

Minimax used nearly its entire 200-millisecond budget on average in both matchups. Its mean decision time was approximately 198 milliseconds against AlphaZero and 196 milliseconds against PPO. Its over-budget move rate was also high, indicating that the search frequently reached or slightly exceeded the time limit.

AlphaZero used approximately 23.3% of the available budget on average, with a mean decision time of approximately 46.6 milliseconds. Its 95th-percentile decision time was close to the 200-millisecond limit, and some moves exceeded the budget.

PPO was substantially faster than the other two agents. Its mean decision time was approximately 0.33 milliseconds, and its 95th-percentile decision time was approximately 1.15 milliseconds. It did not record any over-budget moves in this evaluation.

### 5.3 Game Length

The average game length was 24.85 turns for Minimax-versus-AlphaZero matches and 19.45 turns for Minimax-versus-PPO matches. The shorter average game length in the PPO matchup indicates that those games tended to reach a final outcome sooner. However, game length alone does not establish playing strength; it must be interpreted alongside win rates and the agents' decisions.

## 6. Discussion

The results show that both reinforcement-learning-based agents performed better than the Minimax baseline in the evaluated matches. AlphaZero achieved an 85% win rate against Minimax, while PPO achieved a 75% win rate. Both agents also used less computation time on average than Minimax.

AlphaZero's results suggest that combining neural-network evaluations with MCTS can be effective in Connect Six. The policy network guides the search toward promising moves, while the value network estimates the quality of board positions. This allows the agent to use learned patterns when deciding which parts of the search tree deserve attention. The result is consistent with the motivation behind AlphaZero, which combines self-play learning with search rather than relying entirely on a fixed heuristic.

PPO also performed well despite using a different approach. Instead of conducting a large tree search for each decision, it uses a learned policy to select actions directly. Its very low decision time suggests that this approach can be computationally efficient during inference. The tactical overrides may also help the agent respond to immediate winning opportunities and threats without requiring a deeper search.

Minimax provides a useful baseline because it uses an explicit search process and heuristic evaluation. However, the results also reveal a limitation of the particular configuration used in the tournament. Minimax frequently consumed its full time budget, and its candidate-move restriction limited the positions it could consider. Its performance should therefore not be interpreted as the maximum possible strength of Minimax. A different search depth, candidate limit, heuristic, or computational budget could produce different results.

It is also important to interpret the timing comparison carefully. The agents shared a wall-clock time ceiling, but they did not perform the same amount or type of computation. AlphaZero's search was stopped by its time limit when necessary, while PPO often selected an action much faster than the available budget. These results therefore compare practical decision time under a shared deadline, rather than comparing equal numbers of operations.

There are several limitations to this experiment. First, the evaluation used 30 opening positions per matchup. Although color swapping and paired bootstrap intervals improve the comparison, a larger and more diverse set of opening positions would provide stronger evidence. Second, the results depend on the specific saved checkpoints and the opening-generation procedure. They do not establish that one algorithm will always outperform another across every possible Connect Six position.

Third, the final evaluation compared each learned agent against Minimax, but did not include a direct AlphaZero-versus-PPO tournament. As a result, the results do not establish a definitive ranking between AlphaZero and PPO. Although AlphaZero won more games against Minimax than PPO did, this does not prove that AlphaZero would win a direct matchup against PPO.

Finally, the final notebook includes improvements such as replay-data filtering and warm-starting for AlphaZero, as well as symmetry-based augmentation for PPO. However, the saved checkpoints used in the final evaluation were not retrained for these changes. Therefore, the results should not be presented as evidence that these specific training modifications improved performance. They describe the performance of the checkpoints that were actually evaluated.

Future work could address these limitations by increasing the number of opening positions, evaluating all three agents against one another, and testing multiple checkpoints or training seeds. It would also be useful to experiment with different Minimax search depths and candidate limits, as well as different MCTS simulation budgets and PPO training settings. These experiments could provide a clearer picture of how model selection and computational constraints affect performance.

## 7. Ethics and Privacy

This project uses a simulated board game environment and does not rely on personal data or information about real individuals. As a result, direct privacy risks are limited. The main ethical consideration is the accurate reporting of experimental results. Performance claims should reflect the actual evaluation procedure and should not imply that a limited set of matches proves universal superiority.

The project also emphasizes reproducibility by using saved checkpoints, fixed opening-generation seeds, documented evaluation settings, and recorded game outcomes. Reporting computational constraints and limitations helps prevent misleading comparisons between algorithms that use different forms of computation.

## 8. Conclusion

This project compared Minimax with Alpha-Beta pruning, AlphaZero with MCTS, and PPO in a 19×19 Connect Six environment. Using 30 paired opening positions and 60 games per matchup, AlphaZero won 85% of its games against Minimax, while PPO won 75%. Both learned agents also used less decision time on average than the Minimax baseline.

These findings suggest that reinforcement-learning-based approaches can provide a strong balance between playing performance and computational efficiency in Connect Six. AlphaZero achieved the higher win rate against Minimax, while PPO had the lowest decision time. However, the results are limited to the evaluated checkpoints and experimental settings. A larger tournament that includes direct comparisons between all three agents would be a useful next step toward a more complete comparison.

## References

Browne, C. B., Powley, E., Whitehouse, D., Lucas, S. M., Cowling, P. I., Rohlfshagen, P., Tavener, S., Perez, D., Samothrakis, S., & Colton, S. (2012). A survey of Monte Carlo tree search methods. *IEEE Transactions on Computational Intelligence and AI in Games, 4*(1), 1–43. https://doi.org/10.1109/TCIAIG.2012.2186810

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms*. arXiv. https://arxiv.org/abs/1707.06347

Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., Lillicrap, T., Simonyan, K., & Hassabis, D. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. *Science, 362*(6419), 1140–1144. https://doi.org/10.1126/science.aar6404

Wu, I.-C., Huang, D.-Y., & Chang, H.-C. (2005). Connect6. *ICGA Journal, 28*(4), 235–242. https://doi.org/10.3233/ICG-2005-28405

Yen, S.-J., Yang, J.-K., Kao, K.-Y., & Yang, T.-N. (2012). Bitboard knowledge base system and elegant search architectures for Connect6. *Knowledge-Based Systems, 34*, 43–54. https://doi.org/10.1016/j.knosys.2012.05.002
