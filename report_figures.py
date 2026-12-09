import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "minimax_evaluation_results.json"
FIGURES_DIR = ROOT / "figures"


def opening_score_differences(matchup):
    by_opening = defaultdict(list)
    for game in matchup["individual_games"]:
        if game["winner"] == "A":
            score = 1.0
        elif game["winner"] == "B":
            score = 0.0
        else:
            score = 0.5
        by_opening[game["opening_position"]].append(score)

    differences = []
    for opening in sorted(by_opening):
        mean_a_score = float(np.mean(by_opening[opening]))
        differences.append(2.0 * mean_a_score - 1.0)
    return np.asarray(differences)


def matchup_agent_names(name):
    left, right = name.split(" vs ")
    return left, right


def generate_figures():
    results = json.loads(RESULTS_PATH.read_text())
    matchups = results["matchups"]
    FIGURES_DIR.mkdir(exist_ok=True)

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
    })

    names = list(matchups)
    short_names = ["Minimax vs AZ", "Minimax vs PPO", "AlphaZero vs PPO"]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    a_wins = [matchups[name]["a_wins"] for name in names]
    draws = [matchups[name]["draws"] for name in names]
    b_wins = [matchups[name]["b_wins"] for name in names]
    y = np.arange(len(names))
    ax.barh(y, a_wins, color="#4C78A8", label="A wins")
    ax.barh(y, draws, left=a_wins, color="#A0A0A0", label="Draw")
    ax.barh(y, b_wins, left=np.asarray(a_wins) + np.asarray(draws),
            color="#F58518", label="B wins")
    for i, name in enumerate(names):
        left_name, right_name = matchup_agent_names(name)
        ax.text(a_wins[i] / 2, i, str(a_wins[i]), ha="center", va="center",
                color="white", weight="bold")
        if draws[i]:
            ax.text(a_wins[i] + draws[i] / 2, i, str(draws[i]), ha="center",
                    va="center", color="white", weight="bold")
        ax.text(a_wins[i] + draws[i] + b_wins[i] / 2, i, str(b_wins[i]),
                ha="center", va="center", color="white", weight="bold")
    ax.set_yticks(y, short_names)
    ax.set_xlabel("Games (60 per matchup)")
    ax.set_title("Head-to-head outcomes")
    ax.invert_yaxis()
    ax.set_xlim(0, 60)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.28),
              frameon=False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "outcomes.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, name in enumerate(names):
        left_name, right_name = matchup_agent_names(name)
        mean = matchups[name]["paired_score_difference_a_minus_b"]
        low, high = matchups[name]["paired_score_difference_95_ci"]
        ax.plot([low, high], [i, i], color="#4C78A8", linewidth=3)
        ax.plot(mean, i, "o", color="#F58518", markersize=9,
                label="Paired mean" if i == 0 else None)
        ax.text(high + 0.015, i, f"{mean:+.3f}", va="center", fontsize=10)
    ax.axvline(0, color="#222222", linestyle="--", linewidth=1)
    ax.set_yticks(np.arange(len(names)), [
        "Minimax - AlphaZero",
        "Minimax - PPO",
        "AlphaZero - PPO",
    ])
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Paired score difference (A minus B; 95% bootstrap CI)")
    ax.set_title("Opening-paired score differences")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "paired_score_forest.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12.0, 5.8))
    bar_labels = []
    means = []
    p95 = []
    for name in names:
        left_name, right_name = matchup_agent_names(name)
        matchup_label = {
            "Minimax vs AlphaZero": "vs. AlphaZero",
            "Minimax vs PPO": "vs. PPO",
            "AlphaZero vs PPO": "AZ vs. PPO",
        }[name]
        bar_labels.extend([
            f"{left_name}\n({matchup_label})",
            f"{right_name}\n({matchup_label})",
        ])
        means.extend([
            matchups[name]["a_avg_decision_time_s"],
            matchups[name]["b_avg_decision_time_s"],
        ])
        p95.extend([
            matchups[name]["a_p95_decision_time_s"],
            matchups[name]["b_p95_decision_time_s"],
        ])
    x = np.arange(len(bar_labels))
    width = 0.36
    ax.bar(x - width / 2, means, width, color="#4C78A8", label="Mean")
    ax.bar(x + width / 2, p95, width, color="#F58518", label="95th percentile")
    ax.axhline(results["evaluation_settings"]["per_move_compute_budget_s"],
               color="#222222", linestyle="--", linewidth=1.2,
               label="200 ms budget")
    ax.set_yscale("log")
    ax.set_xticks(x, bar_labels, fontsize=9.5)
    ax.tick_params(axis="x", pad=8)
    for group_boundary in (1.5, 3.5):
        ax.axvline(group_boundary, color="#808080", linestyle=":",
                   linewidth=1, alpha=0.45)
    ax.set_ylabel("Decision time (seconds, log scale)")
    ax.set_title("Latency and over-cap reference")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "latency.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    distributions = []
    for name in names:
        left_name, right_name = matchup_agent_names(name)
        differences = opening_score_differences(matchups[name])
        distributions.append(differences)
        positions = len(distributions)
        ax.scatter(np.full(len(differences), positions),
                   differences, s=28, alpha=0.75,
                   color="#4C78A8", edgecolor="none")
        ax.plot([positions - 0.25, positions + 0.25],
                [differences.mean(), differences.mean()],
                color="#F58518", linewidth=4)
    ax.axhline(0, color="#222222", linestyle="--", linewidth=1)
    ax.set_xticks([1, 2, 3], [
        "Minimax minus AlphaZero",
        "Minimax minus PPO",
        "AlphaZero minus PPO",
    ])
    ax.set_ylabel("Paired opening score difference")
    ax.set_title("Consistency across 30 opening pairs")
    ax.set_ylim(-1.1, 1.1)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "opening_distributions.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    print("Generated:")
    for path in sorted(FIGURES_DIR.glob("*.png")):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    generate_figures()
