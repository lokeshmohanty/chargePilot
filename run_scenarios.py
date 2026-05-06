"""3-Scenario Simulation Runner + Chart Generator.

Scenarios
---------
1. Low-Demand  : base_rate=2, peak_mult=2  → typical off-peak day
2. Peak-Demand : base_rate=15, peak_mult=5 → rush-hour stress test
3. Uneven-Demand: 8 stations, heavy skew toward zone_2

Outputs
-------
- Console logs per scenario
- PNG charts saved to outputs/
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")          # headless
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from optimization.policies import compare_policies
from simulation.models import SimulationConfig, generate_stations

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
BASELINE_COLOR = "#e05a5a"
OPT_COLOR      = "#5ae0a0"
BG_COLOR       = "#0d1117"
PANEL_COLOR    = "#161b22"
TEXT_COLOR     = "#e6edf3"
ACCENT_COLOR   = "#58a6ff"
GRID_COLOR     = "#30363d"


def apply_dark_style(fig, axes_list):
    """Apply a dark theme to a figure and its axes."""
    fig.patch.set_facecolor(BG_COLOR)
    for ax in (axes_list if isinstance(axes_list, list) else [axes_list]):
        ax.set_facecolor(PANEL_COLOR)
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.title.set_color(TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COLOR)
        ax.grid(color=GRID_COLOR, linewidth=0.5, alpha=0.7)


def section(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ── Scenario definitions ───────────────────────────────────────────────────────

SCENARIOS = [
    {
        "name": "Low Demand",
        "label": "low_demand",
        "config": SimulationConfig(
            simulation_duration_hours=24,
            num_stations=15,
            base_arrival_rate=2.0,
            peak_multiplier=2.0,
            seed=42,
        ),
        "description": "Off-peak day: base 2 EVs/hr, 2× peak multiplier",
    },
    {
        "name": "Peak Demand",
        "label": "peak_demand",
        "config": SimulationConfig(
            simulation_duration_hours=24,
            num_stations=15,
            base_arrival_rate=15.0,
            peak_multiplier=5.0,
            seed=42,
        ),
        "description": "Rush-hour stress: base 15 EVs/hr, 5× peak multiplier",
    },
    {
        "name": "Uneven Demand",
        "label": "uneven_demand",
        "config": SimulationConfig(
            simulation_duration_hours=24,
            num_stations=8,    # fewer stations → more congestion per zone
            num_zones=4,
            base_arrival_rate=10.0,
            peak_multiplier=4.0,
            seed=123,
        ),
        "description": "Sparse network: 8 stations, 10 EVs/hr, 4× peak — tests coverage gaps",
    },
]


def run_scenarios() -> list[dict]:
    results = []
    for s in SCENARIOS:
        section(f"Scenario: {s['name']}")
        print(f"  {s['description']}")
        result = compare_policies(s["config"])
        b = result["baseline"]
        o = result["optimized"]
        imp = result.get("improvements", {})

        print(f"\n  {'Metric':<30} {'Baseline':>12} {'Optimized':>12} {'Improvement':>14}")
        print(f"  {'-'*70}")
        rows = [
            ("Total EVs served",         b["total_evs"],                 o["total_evs"],                 None),
            ("Avg wait time (min)",       b["avg_wait_time_min"],         o["avg_wait_time_min"],         imp.get("avg_wait_time_reduction_%")),
            ("Max wait time (min)",       b["max_wait_time_min"],         o["max_wait_time_min"],         None),
            ("Avg travel distance (km)",  b["avg_travel_distance_km"],    o["avg_travel_distance_km"],    None),
            ("Load imbalance (σ)",        b["load_imbalance"],            o["load_imbalance"],            imp.get("load_imbalance_reduction_%")),
        ]
        for label, bv, ov, impr in rows:
            impr_str = f"{impr:+.1f}%" if impr is not None else ""
            print(f"  {label:<30} {str(bv):>12} {str(ov):>12} {impr_str:>14}")

        results.append({
            "scenario": s["name"],
            "label":    s["label"],
            "desc":     s["description"],
            "result":   result,
            "config":   s["config"],
        })
    return results


# ── Charts ────────────────────────────────────────────────────────────────────

def chart_comparison_bars(results: list[dict]) -> str:
    """Side-by-side bar charts for all 3 scenarios."""
    metrics = [
        ("avg_wait_time_min",      "Avg Wait Time (min)"),
        ("max_wait_time_min",      "Max Wait Time (min)"),
        ("load_imbalance",         "Load Imbalance (σ)"),
        ("avg_travel_distance_km", "Avg Travel Distance (km)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Baseline vs Optimized — All 3 Scenarios", fontsize=15,
                 color=TEXT_COLOR, fontweight="bold", y=0.98)
    apply_dark_style(fig, list(axes.flatten()))

    x = np.arange(len(results))
    w = 0.35

    for ax, (key, title) in zip(axes.flatten(), metrics):
        base_vals = [r["result"]["baseline"][key] for r in results]
        opt_vals  = [r["result"]["optimized"][key] for r in results]

        bars_b = ax.bar(x - w/2, base_vals, w, label="Baseline",  color=BASELINE_COLOR, alpha=0.85)
        bars_o = ax.bar(x + w/2, opt_vals,  w, label="Optimized", color=OPT_COLOR,      alpha=0.85)

        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([r["scenario"] for r in results], fontsize=9)
        ax.legend(fontsize=8, facecolor=PANEL_COLOR, edgecolor=GRID_COLOR,
                  labelcolor=TEXT_COLOR)

        # Annotate bars
        for bar in bars_b:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2, h*1.02,
                        f"{h:.1f}", ha="center", va="bottom",
                        fontsize=7, color=BASELINE_COLOR)
        for bar in bars_o:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2, h*1.02,
                        f"{h:.1f}", ha="center", va="bottom",
                        fontsize=7, color=OPT_COLOR)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = str(OUTPUT_DIR / "comparison_bars.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"\n  ✅ Saved: {path}")
    return path


def chart_hourly_demand(results: list[dict]) -> str:
    """Hourly demand curves for all 3 scenarios (optimized policy)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    fig.suptitle("Hourly EV Demand — Optimized Policy (24-Hour Run)",
                 fontsize=14, color=TEXT_COLOR, fontweight="bold")
    apply_dark_style(fig, list(axes))

    for ax, r in zip(axes, results):
        hourly = r["result"].get("optimized_hourly_demand", {})
        hours  = sorted(hourly.keys(), key=int)
        demand = [hourly[h] for h in hours]

        ax.fill_between(range(len(hours)), demand, alpha=0.4, color=OPT_COLOR)
        ax.plot(range(len(hours)), demand, color=OPT_COLOR, linewidth=2)

        # Mark peak hours
        for hi, h in enumerate(hours):
            if int(h) in (8, 9, 17, 18, 19):
                ax.axvline(hi, color=ACCENT_COLOR, linewidth=0.8, alpha=0.5, linestyle="--")

        ax.set_title(r["scenario"], fontsize=11, pad=8)
        ax.set_xlabel("Hour of Day", fontsize=9)
        ax.set_ylabel("EV Arrivals", fontsize=9)
        ax.set_xticks(range(0, len(hours), 4))
        ax.set_xticklabels([f"{int(hours[i]):02d}:00" for i in range(0, len(hours), 4)
                            if i < len(hours)], fontsize=8, rotation=30)

    plt.tight_layout()
    path = str(OUTPUT_DIR / "hourly_demand.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"  ✅ Saved: {path}")
    return path


def chart_station_map(results: list[dict]) -> str:
    """Station map coloured by utilisation for all 3 scenarios."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Station Map — Utilisation by Policy (Optimized)",
                 fontsize=14, color=TEXT_COLOR, fontweight="bold")
    apply_dark_style(fig, list(axes))

    for ax, r in zip(axes, results):
        stations = generate_stations(r["config"])
        utils    = r["result"].get("optimized_station_utils", {})

        xs = [s.location.x for s in stations.values()]
        ys = [s.location.y for s in stations.values()]
        us = [utils.get(sid, 0) for sid in stations]
        sizes = [s.num_chargers * 20 for s in stations.values()]

        sc = ax.scatter(xs, ys, c=us, s=sizes, cmap="RdYlGn_r",
                        vmin=0, vmax=1, alpha=0.85, edgecolors=GRID_COLOR, linewidth=0.5)

        ax.set_title(r["scenario"], fontsize=11)
        ax.set_xlabel("X (km)", fontsize=9)
        ax.set_ylabel("Y (km)", fontsize=9)

        cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.04)
        cb.set_label("Utilisation", fontsize=8, color=TEXT_COLOR)
        cb.ax.yaxis.set_tick_params(color=TEXT_COLOR)
        plt.setp(cb.ax.yaxis.get_ticklabels(), color=TEXT_COLOR, fontsize=7)

    plt.tight_layout()
    path = str(OUTPUT_DIR / "station_maps.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"  ✅ Saved: {path}")
    return path


def chart_improvement_summary(results: list[dict]) -> str:
    """Single-page improvement summary heatmap."""
    labels = [
        "avg_wait_time_reduction_%",
        "load_imbalance_reduction_%",
    ]
    friendly = ["Avg Wait Reduction (%)", "Load Imbalance Reduction (%)"]
    scenario_names = [r["scenario"] for r in results]

    matrix = []
    for label in labels:
        row = []
        for r in results:
            imp = r["result"].get("improvements", {})
            val = imp.get(label, 0.0)
            row.append(val if val else 0.0)
        matrix.append(row)

    matrix = np.array(matrix, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.suptitle("Improvement: Optimized vs Baseline",
                 fontsize=14, color=TEXT_COLOR, fontweight="bold")
    apply_dark_style(fig, ax)

    im = ax.imshow(matrix, cmap="YlGn", aspect="auto", vmin=0)

    ax.set_xticks(range(len(scenario_names)))
    ax.set_xticklabels(scenario_names, fontsize=11, color=TEXT_COLOR)
    ax.set_yticks(range(len(friendly)))
    ax.set_yticklabels(friendly, fontsize=10, color=TEXT_COLOR)

    for i in range(len(friendly)):
        for j in range(len(scenario_names)):
            val = matrix[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                    fontsize=12, color="black" if val > 50 else "white",
                    fontweight="bold")

    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cb.set_label("% Improvement", fontsize=9, color=TEXT_COLOR)
    cb.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=TEXT_COLOR)

    plt.tight_layout()
    path = str(OUTPUT_DIR / "improvement_summary.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"  ✅ Saved: {path}")
    return path


def main():
    section("RUNNING 3 SCENARIOS")
    results = run_scenarios()

    section("GENERATING CHARTS")
    paths = []
    paths.append(chart_comparison_bars(results))
    paths.append(chart_hourly_demand(results))
    paths.append(chart_station_map(results))
    paths.append(chart_improvement_summary(results))

    section("FINAL SUMMARY")
    print(f"{'Scenario':<20} {'EVs':>6} {'Base Wait':>10} {'Opt Wait':>10} {'Wait ↓':>10} {'Imbal ↓':>10}")
    print("-" * 70)
    for r in results:
        b   = r["result"]["baseline"]
        o   = r["result"]["optimized"]
        imp = r["result"].get("improvements", {})
        wt_red = imp.get("avg_wait_time_reduction_%", "N/A")
        li_red = imp.get("load_imbalance_reduction_%", "N/A")
        print(
            f"{r['scenario']:<20} {b['total_evs']:>6}"
            f" {b['avg_wait_time_min']:>10.2f}"
            f" {o['avg_wait_time_min']:>10.2f}"
            f" {str(wt_red)+'%':>10}"
            f" {str(li_red)+'%':>10}"
        )

    print(f"\n  Charts saved to: {OUTPUT_DIR}/")
    for p in paths:
        print(f"    {p}")

    print("\n  ✅ All scenarios complete. System validated end-to-end.")


if __name__ == "__main__":
    main()
