import csv
import os
import numpy as np
import matplotlib.pyplot as plt

OUTPUT_DIR = os.path.join("docs", "images")
SWEEP_CSV_CANDIDATES = [
    "week4_threshold_sweep.csv",
    os.path.join("benchmark", "week4_threshold_sweep.csv"),
]

# Publication styling (clean sans-serif, high contrast, subtle grid)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "navy": "#1F4E79",
    "teal": "#2A9D8F",
    "amber": "#E9A825",
    "coral": "#D1495B",
    "slate": "#5C6B73",
    "light_green": "#E8F5E9",
}


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_stage_evolution():
    """Chart 1: 3-Stage Evolution (Concurrency = 4) p50 & p95 TTFT."""
    stages = [
        "Week 1\nBaseline\n(Local GPU Only)",
        "Week 2\n+ Tier-1\nSemantic Cache",
        "Week 3\nFull Gateway\n(Overall)",
        "Week 3\nLocal GPU Tier\n(Post-Overflow)",
    ]
    # Empirical values from Week 1-3 benchmarks (qwen2.5:1.5b baseline)
    p50_ttft = [4320.8, 38.8, 109.5, 40.0]     # ms (Week 3 Local/Cache median)
    p95_ttft = [6719.8, 8096.8, 6581.2, 700.0] # ms (700 ms from Prometheus local-m2-1.5b p95)

    x = np.arange(len(stages))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars_p50 = ax.bar(x - width / 2, p50_ttft, width, label="p50 TTFT (Median)", color=PALETTE["teal"], edgecolor="#1D6F65")
    bars_p95 = ax.bar(x + width / 2, p95_ttft, width, label="p95 TTFT (Tail)", color=PALETTE["navy"], edgecolor="#14324D")

    ax.set_ylabel("Time-to-First-Token — TTFT (ms)")
    ax.set_title("3-Stage Gateway Evolution under Concurrency = 4 (TTFT Reduction)")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, 9600)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Value labels on bars
    for bars in (bars_p50, bars_p95):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:,.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
            )

    # Callout highlighting ~90% local GPU tail reduction
    ax.annotate(
        "~90% local GPU p95 drop\n(6,719.8 ms → ~700 ms)",
        xy=(3 + width / 2, 750),
        xytext=(2.15, 3600),
        arrowprops=dict(arrowstyle="->", color=PALETTE["coral"], lw=1.4),
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["coral"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=PALETTE["coral"], alpha=0.95),
    )

    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", loc="upper right")
    out_path = os.path.join(OUTPUT_DIR, "stage_evolution_ttft.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def plot_cache_threshold_ablation():
    """Chart 2: Semantic Cache Similarity Threshold (theta) Sensitivity & Poisoning."""
    thresholds = [0.75, 0.85, 0.90, 0.96]
    true_hit_pct = [100.0, 100.0, 100.0, 60.0]
    false_pos_pct = [100.0, 0.0, 0.0, 0.0]

    fig, ax = plt.subplots(figsize=(7.6, 4.5))

    # Highlight safe operating zone (0.85 - 0.90)
    ax.axvspan(0.85, 0.90, color=PALETTE["light_green"], alpha=0.85, label="Safe Operating Zone (θ = 0.85–0.90)")

    ax.plot(
        thresholds, true_hit_pct, marker="o", linewidth=2.4, markersize=7,
        color=PALETTE["teal"], label="True Paraphrase Hit Rate (%)"
    )
    ax.plot(
        thresholds, false_pos_pct, marker="s", linewidth=2.4, markersize=7, linestyle="--",
        color=PALETTE["coral"], label="False-Positive Poisoning Rate (%)"
    )

    for t, hit, fp in zip(thresholds, true_hit_pct, false_pos_pct):
        ax.annotate(f"{hit:.0f}%", (t, hit), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["teal"])
        offset_y = -15 if (t == 0.75) else 8
        ax.annotate(f"{fp:.0f}%", (t, fp), textcoords="offset points", xytext=(0, offset_y),
                    ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["coral"])

    ax.set_xlabel("Cosine Similarity Threshold (θ) — all-MiniLM-L6-v2")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Tier-1 Semantic Cache: Threshold Sensitivity vs. Cache Poisoning")
    ax.set_xticks(thresholds)
    ax.set_xlim(0.73, 0.98)
    ax.set_ylim(-8, 114)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", loc="center left")

    out_path = os.path.join(OUTPUT_DIR, "cache_threshold_ablation.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def plot_routing_cost_offload():
    """Chart 3: Week 3 Traffic Split & Zero-Cost Offload Breakdown."""
    categories = [
        "Redis Semantic Cache\n(Tier-1 Hit, $0)",
        "Local GPU Simple\n(qwen2.5:1.5b, $0)",
        "Cloud Hard Reasoning\n(Gemini, Paid/API)",
        "Cloud Queue Overflow\n(Gemini, Tail Protection)",
    ]
    counts = [10, 3, 5, 2]
    total = sum(counts)
    pcts = [c / total * 100.0 for c in counts]
    colors = [PALETTE["teal"], "#52B788", PALETTE["navy"], PALETTE["amber"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.3), gridspec_kw={"width_ratios": [1.5, 1.0]})

    # Left: Horizontal breakdown by decision path
    y = np.arange(len(categories))
    bars = ax1.barh(y, pcts, color=colors, edgecolor="#333333", height=0.58)
    ax1.set_yticks(y)
    ax1.set_yticklabels(categories)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of Total Requests (%)")
    ax1.set_title("Week 3 Routing Decision Split (N = 20)")
    ax1.set_xlim(0, 62)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, count, pct in zip(bars, counts, pcts):
        ax1.annotate(
            f"{pct:.0f}% ({count} reqs)",
            xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    # Right: Stacked Cost-Offload Summary (Zero-Cost Local vs Cloud API)
    zero_cost = pcts[0] + pcts[1]  # 65%
    cloud_api = pcts[2] + pcts[3]  # 35%

    ax2.bar(["Traffic Split"], [zero_cost], width=0.48, color=PALETTE["teal"], edgecolor="#1D6F65",
            label=f"Zero-Cost Offload ({zero_cost:.0f}%)")
    ax2.bar(["Traffic Split"], [cloud_api], width=0.48, bottom=[zero_cost], color=PALETTE["navy"], edgecolor="#14324D",
            label=f"Cloud API Tier ({cloud_api:.0f}%)")

    ax2.text(0, zero_cost / 2, f"Zero-Cost\nOffload\n{zero_cost:.0f}%", ha="center", va="center",
             color="white", fontweight="bold", fontsize=10.5)
    ax2.text(0, zero_cost + cloud_api / 2, f"Cloud API\n{cloud_api:.0f}%", ha="center", va="center",
             color="white", fontweight="bold", fontsize=10.5)

    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Percentage of Workload (%)")
    ax2.set_title("Zero-Cost Offload Summary")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "routing_cost_offload.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def plot_complexity_sweep_pareto():
    """Chart 4: Week 4 Complexity Threshold (C) Sweep (reads week4_threshold_sweep.csv)."""
    csv_path = next((p for p in SWEEP_CSV_CANDIDATES if os.path.exists(p)), None)
    if csv_path is None:
        print("[SKIP] week4_threshold_sweep.csv not found yet. Run benchmark_week4_sweep.py first to generate Chart 4.")
        return

    thresholds, offload_pcts, accuracy_pcts = [], [], []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            thresholds.append(float(row["threshold"]))
            offload_pcts.append(float(row["local_offload_pct"]))
            accuracy_pcts.append(float(row["accuracy_pct"]))

    if not thresholds:
        print(f"[SKIP] {csv_path} is empty.")
        return

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.plot(thresholds, offload_pcts, marker="o", linewidth=2.4, markersize=7,
            color=PALETTE["navy"], label="Local GPU Offload Rate (%)")
    ax.plot(thresholds, accuracy_pcts, marker="D", linewidth=2.4, markersize=7,
            color=PALETTE["teal"], label="Router Classification Accuracy (%)")

    for c, off, acc in zip(thresholds, offload_pcts, accuracy_pcts):
        ax.annotate(f"{off:.0f}%", (c, off), textcoords="offset points", xytext=(0, -15),
                    ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])
        ax.annotate(f"{acc:.0f}%", (c, acc), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["teal"])

    ax.axvline(0.50, color=PALETTE["amber"], linestyle=":", linewidth=1.8, label="Default Threshold (C = 0.50)")
    ax.set_xlabel("Complexity Router Threshold (C)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Tier-2 Complexity Router: Offload vs. Accuracy Across Thresholds (C)")
    ax.set_xticks(thresholds)
    ax.set_ylim(-5, 114)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", loc="lower right")

    out_path = os.path.join(OUTPUT_DIR, "complexity_threshold_pareto.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    ensure_output_dir()
    plot_stage_evolution()
    plot_cache_threshold_ablation()
    plot_routing_cost_offload()
    plot_complexity_sweep_pareto()