"""
analyze.py — SUMO multi-seed comparison: Var1–Var6
Seeds 42–46; reports mean ± std across seeds for every metric.
Includes:
  • Full 6-scenario comparison table and three plots
  • Cycle-length trend summary (Var1 80s → Var5 65s → Var4 45s)
  • Per-approach waiting time breakdown (Kantstraße vs Bleibtreustraße)
    for Var1, Var3, and Var6
"""

import os
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE      = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = {
    "Var1 (Status Quo, 80s)":           "Var1",
    "Var2 (Roundabout)":                "Var2",
    "Var3 (Green-Split Opt., 80s)":     "Var3",
    "Var4 (Webster-Optimal, 45s)":      "Var4",
    "Var5 (65s Cycle, Midpoint)":       "Var5",
    "Var6 (Synergy: 80s + Max Split)":  "Var6",
}
SEEDS  = list(range(42, 47))
COLORS = {
    "Var1 (Status Quo, 80s)":           "#2166ac",
    "Var2 (Roundabout)":                "#d6604d",
    "Var3 (Green-Split Opt., 80s)":     "#1a9641",
    "Var4 (Webster-Optimal, 45s)":      "#d4ac0d",
    "Var5 (65s Cycle, Midpoint)":       "#8e44ad",
    "Var6 (Synergy: 80s + Max Split)":  "#e67e22",
}

# Cycle-length variants for the intergreen-overhead trend table
CYCLE_VARIANTS = [
    # (label,        scenario_key,               cycle_s, intergreen_s)
    ("Var1 80s",  "Var1 (Status Quo, 80s)",          80,    21),
    ("Var5 65s",  "Var5 (65s Cycle, Midpoint)",      65,    21),
    ("Var4 45s",  "Var4 (Webster-Optimal, 45s)",     45,    21),
]

# Approach classification:
#   Kantstraße  = flows departing from -E0 (West) or -E1 (East/Ost)
#                 → vehicle IDs start with "f_W-" or "f_O-"
#   Bleibtreustraße = flows departing from -E2 (North) or -E3 (South)
#                 → vehicle IDs start with "f_N-" or "f_S-"
APPROACH_SCENARIOS = ["Var1 (Status Quo, 80s)",
                      "Var3 (Green-Split Opt., 80s)",
                      "Var6 (Synergy: 80s + Max Split)"]


# ── helpers ───────────────────────────────────────────────────────────────────

def result_file(folder, seed, suffix):
    return os.path.join(BASE, folder, "results", f"seed{seed}_{suffix}")


def parse_tree(path):
    return ET.parse(path).getroot()


def pct(arr, q):
    return float(np.percentile(arr, q)) if len(arr) else float("nan")


def ms(values):
    a = np.array(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=0))


def approach_of(vehicle_id):
    """Return 'Kantstraße', 'Bleibtreustraße', or None."""
    vid = vehicle_id.split(".")[0]   # strip seed suffix e.g. "f_W-E.3" → "f_W-E"
    if vid.startswith(("f_W-", "f_O-")):
        return "Kantstraße"
    if vid.startswith(("f_N-", "f_S-")):
        return "Bleibtreustraße"
    return None


# ── 1. tripinfo (system-wide) ─────────────────────────────────────────────────

def parse_tripinfo_seed(folder, seed):
    root = parse_tree(result_file(folder, seed, "tripinfo.xml"))
    rows = []
    for ti in root.iter("tripinfo"):
        rows.append({
            "id":          ti.get("id", ""),
            "duration":    float(ti.get("duration",    0)),
            "waitingTime": float(ti.get("waitingTime", 0)),
            "timeLoss":    float(ti.get("timeLoss",    0)),
        })
    return pd.DataFrame(rows)


def tripinfo_stats_multi(folder):
    seed_means   = defaultdict(list)
    seed_medians = defaultdict(list)
    seed_p95s    = defaultdict(list)
    all_dfs      = []

    for seed in SEEDS:
        df = parse_tripinfo_seed(folder, seed)
        all_dfs.append(df)
        for col in ("duration", "waitingTime", "timeLoss"):
            seed_means[col].append(df[col].mean())
            seed_medians[col].append(df[col].median())
            seed_p95s[col].append(pct(df[col].values, 95))

    stats = {}
    for col in ("duration", "waitingTime", "timeLoss"):
        stats[col] = {
            "mean":   ms(seed_means[col]),
            "median": ms(seed_medians[col]),
            "p95":    ms(seed_p95s[col]),
        }
    return stats, all_dfs


# ── 1b. per-approach waiting time ─────────────────────────────────────────────

def approach_waiting_multi(folder):
    """
    Returns {approach: (mean_of_seed_means, std_of_seed_means)}
    for Kantstraße and Bleibtreustraße separately.
    """
    seed_means = {"Kantstraße": [], "Bleibtreustraße": []}

    for seed in SEEDS:
        df = parse_tripinfo_seed(folder, seed)
        df["approach"] = df["id"].apply(approach_of)
        for appr in ("Kantstraße", "Bleibtreustraße"):
            sub = df[df["approach"] == appr]["waitingTime"]
            seed_means[appr].append(sub.mean() if len(sub) else float("nan"))

    return {appr: ms(vals) for appr, vals in seed_means.items()}


# ── 2. emissions ──────────────────────────────────────────────────────────────

def parse_emissions_seed(folder, seed):
    root = parse_tree(result_file(folder, seed, "emissions.xml"))
    totals = defaultdict(lambda: {"CO2": 0.0, "fuel": 0.0, "NOx": 0.0})
    for ts in root.iter("timestep"):
        for veh in ts.iter("vehicle"):
            vid = veh.get("id")
            totals[vid]["CO2"]  += float(veh.get("CO2",  0))
            totals[vid]["fuel"] += float(veh.get("fuel", 0))
            totals[vid]["NOx"]  += float(veh.get("NOx",  0))
    df = pd.DataFrame.from_dict(totals, orient="index")
    if df.empty:
        df = pd.DataFrame(columns=["CO2", "fuel", "NOx"])
    return df


def emissions_stats_multi(folder):
    totals_co2, totals_fuel, totals_nox = [], [], []
    pv_co2,     pv_fuel,     pv_nox     = [], [], []

    for seed in SEEDS:
        df = parse_emissions_seed(folder, seed)
        totals_co2.append(df["CO2"].sum()  / 1000)
        totals_fuel.append(df["fuel"].sum())
        totals_nox.append(df["NOx"].sum())
        pv_co2.append(df["CO2"].mean()  / 1000)
        pv_fuel.append(df["fuel"].mean())
        pv_nox.append(df["NOx"].mean())

    return {
        "total_CO2_g":     ms(totals_co2),
        "total_fuel_ml":   ms(totals_fuel),
        "total_NOx_mg":    ms(totals_nox),
        "per_veh_CO2_g":   ms(pv_co2),
        "per_veh_fuel_ml": ms(pv_fuel),
        "per_veh_NOx_mg":  ms(pv_nox),
    }


# ── 3. queue ──────────────────────────────────────────────────────────────────

def parse_queue_seed(folder, seed):
    root = parse_tree(result_file(folder, seed, "queue.xml"))
    lane_max = defaultdict(float)
    for data in root.iter("data"):
        for lane in data.iter("lane"):
            lid = lane.get("id")
            ql  = float(lane.get("queueing_length", 0))
            if ql > lane_max[lid]:
                lane_max[lid] = ql
    return dict(lane_max)


def queue_stats_multi(folder):
    per_lane = defaultdict(list)
    overall  = []
    for seed in SEEDS:
        qd = parse_queue_seed(folder, seed)
        for lane, val in qd.items():
            per_lane[lane].append(val)
        overall.append(max(qd.values(), default=0))
    lane_stats = {lane: ms(vals) for lane, vals in per_lane.items()}
    return lane_stats, ms(overall)


# ── 4. summary ────────────────────────────────────────────────────────────────

def parse_summary_seed(folder, seed):
    root = parse_tree(result_file(folder, seed, "summary.xml"))
    rows = []
    for step in root.iter("step"):
        rows.append({
            "time":      float(step.get("time", 0)),
            "meanSpeed": float(step.get("meanSpeed", 0)),
            "running":   int(step.get("running", 0)),
        })
    return pd.DataFrame(rows)


def summary_stats_multi(folder):
    dfs = [parse_summary_seed(folder, seed).set_index("time") for seed in SEEDS]
    combined   = pd.concat(dfs, axis=1, keys=SEEDS)
    mean_speed = combined.xs("meanSpeed", axis=1, level=1).mean(axis=1)
    std_speed  = combined.xs("meanSpeed", axis=1, level=1).std(axis=1)
    return mean_speed, std_speed, dfs


# ── 5. print tables ───────────────────────────────────────────────────────────

def fmt_ms(tup, fmt="{:.2f}"):
    m, s = tup
    return f"{fmt.format(m)} ± {fmt.format(s)}"


def print_table(trip_stats, em_stats, queue_stats, summary_mean_speeds):
    labels = list(SCENARIOS.keys())
    W = 24

    def row(name, vals_ms, fmt="{:.2f}"):
        cells = [fmt_ms(v, fmt) for v in vals_ms]
        print(f"  {name:<36}  " + "  ".join(f"{c:>{W}}" for c in cells))

    def section(title):
        total = 38 + (W + 2) * len(labels)
        print(f"\n{'─'*4} {title} {'─'*(total - len(title) - 6)}")

    total_w = 38 + (W + 2) * len(labels)
    print("\n" + "═" * total_w)
    print("  SUMO Scenario Comparison  ·  Var1–Var6  ·  Seeds 42–46  ·  mean ± std")
    print("═" * total_w)
    header_cells = "  ".join(f"{lbl:>{W}}" for lbl in labels)
    print(f"  {'Metric':<36}  {header_cells}")
    print("─" * total_w)

    section("Trip Duration (s)")
    for lbl, key in [("  Mean across vehicles", "mean"),
                     ("  Median across vehicles", "median"),
                     ("  95th Pct across vehicles", "p95")]:
        row(lbl, [trip_stats[s]["duration"][key] for s in labels])

    section("Waiting Time (s)")
    for lbl, key in [("  Mean", "mean"), ("  Median", "median"), ("  95th Pct", "p95")]:
        row(lbl, [trip_stats[s]["waitingTime"][key] for s in labels])

    section("Time Loss (s)")
    for lbl, key in [("  Mean", "mean"), ("  Median", "median"), ("  95th Pct", "p95")]:
        row(lbl, [trip_stats[s]["timeLoss"][key] for s in labels])

    section("Emissions & Fuel  (mean ± std across seeds)")
    row("  Total CO2 (g)",         [em_stats[s]["total_CO2_g"]     for s in labels], "{:.1f}")
    row("  Total Fuel (ml)",       [em_stats[s]["total_fuel_ml"]   for s in labels], "{:.1f}")
    row("  Total NOx (mg)",        [em_stats[s]["total_NOx_mg"]    for s in labels], "{:.1f}")
    row("  CO2 per vehicle (g)",   [em_stats[s]["per_veh_CO2_g"]   for s in labels], "{:.1f}")
    row("  Fuel per vehicle (ml)", [em_stats[s]["per_veh_fuel_ml"] for s in labels], "{:.1f}")
    row("  NOx per vehicle (mg)",  [em_stats[s]["per_veh_NOx_mg"]  for s in labels], "{:.1f}")

    section("Queue Lengths (vehicles) — mean±std of per-seed max per lane")
    all_lanes = sorted(set().union(*[queue_stats[s][0].keys() for s in labels]))
    for lane in all_lanes:
        vals = [queue_stats[s][0].get(lane, (0.0, 0.0)) for s in labels]
        row(f"  {lane}", vals, "{:.1f}")
    row("  *** Overall Max ***", [queue_stats[s][1] for s in labels], "{:.1f}")

    section("System Mean Speed (m/s) — averaged over time and seeds")
    for s in labels:
        ms_val = summary_mean_speeds[s]
        print(f"  {s:<38}  mean={ms_val.mean():.2f}  "
              f"max={ms_val.max():.2f}  min={ms_val[ms_val >= 0].min():.2f}")

    print("\n" + "═" * total_w + "\n")


def print_cycle_trend(trip_stats):
    print("┌─────────────────────────────────────────────────────────────────────────────┐")
    print("│  Cycle-Length Trend  ·  Var1 (80s) → Var5 (65s) → Var4 (45s)                 │")
    print("├──────────────┬───────────┬──────────────────┬────────────────┬──────────────┤")
    print("│  Scenario    │  Cycle(s) │  Intergreen (s)  │  IG share (%)  │  Mean dur(s) │")
    print("├──────────────┼───────────┼──────────────────┼────────────────┼──────────────┤")
    for label, skey, cycle, ig in CYCLE_VARIANTS:
        ig_pct = ig / cycle * 100
        dur_m  = trip_stats[skey]["duration"]["mean"][0]
        print(f"│  {label:<12}│  {cycle:<9}│  {ig:<16}│  {ig_pct:<14.1f}│  {dur_m:<12.2f}│")
    print("└──────────────┴───────────┴──────────────────┴────────────────┴──────────────┘")
    print()


def print_approach_breakdown(approach_stats):
    """
    Per-approach mean waiting time for Var1, Var3, Var6.
    approach_stats: {scenario_label: {approach: (mean, std)}}
    """
    labels   = APPROACH_SCENARIOS
    approaches = ["Kantstraße", "Bleibtreustraße"]
    W2 = 22

    print("┌" + "─" * (38 + (W2 + 2) * len(labels) + 2) + "┐")
    title = "  Per-Approach Mean Waiting Time (s)  ·  Var1 vs Var3 vs Var6  ·  mean ± std  "
    print(f"│{title:<{38 + (W2+2)*len(labels)}}│")
    print("├" + "─" * 38 + "┬" + ("─" * (W2 + 2) + "┬") * (len(labels) - 1) + "─" * (W2 + 2) + "┤")
    hdr = "  ".join(f"{lbl:>{W2}}" for lbl in labels)
    print(f"│  {'Approach':<34}  │  {hdr}  │")
    print("├" + "─" * 38 + "┼" + ("─" * (W2 + 2) + "┼") * (len(labels) - 1) + "─" * (W2 + 2) + "┤")

    for appr in approaches:
        cells = "  ".join(
            f"{fmt_ms(approach_stats[s][appr]):>{W2}}" for s in labels
        )
        print(f"│  {appr:<34}  │  {cells}  │")

    # ratio row: Bleibtreustraße / Kantstraße
    print("├" + "─" * 38 + "┼" + ("─" * (W2 + 2) + "┼") * (len(labels) - 1) + "─" * (W2 + 2) + "┤")
    ratios = []
    for s in labels:
        kant_m  = approach_stats[s]["Kantstraße"][0]
        blei_m  = approach_stats[s]["Bleibtreustraße"][0]
        ratio   = blei_m / kant_m if kant_m > 0 else float("nan")
        ratios.append(f"{'×'+f'{ratio:.2f}':>{W2}}")
    print(f"│  {'Ratio  Bleibtreu / Kantstr.':<34}  │  {'  '.join(ratios)}  │")
    print("└" + "─" * 38 + "┴" + ("─" * (W2 + 2) + "┴") * (len(labels) - 1) + "─" * (W2 + 2) + "┘")
    print()


# ── 6. plots ──────────────────────────────────────────────────────────────────

def plot_travel_time_boxplot(trip_all_dfs, out_path):
    labels = list(trip_all_dfs.keys())
    n_scenarios = len(labels)
    fig, ax = plt.subplots(figsize=(max(14, n_scenarios * 3.5), 6))

    positions, all_data, colors_bp, tick_pos, tick_lbl = [], [], [], [], []

    for gi, label in enumerate(labels):
        group_start = gi * (len(SEEDS) + 1.5)
        for si, df in enumerate(trip_all_dfs[label]):
            positions.append(group_start + si)
            all_data.append(df["duration"].values)
            colors_bp.append(COLORS[label])
        tick_pos.append(group_start + (len(SEEDS) - 1) / 2)
        tick_lbl.append(label)

    bp = ax.boxplot(all_data, positions=positions, patch_artist=True,
                    widths=0.7, notch=False,
                    medianprops=dict(color="white", linewidth=2))
    for patch, col in zip(bp["boxes"], colors_bp):
        patch.set_facecolor(col); patch.set_alpha(0.75)
    for element in ["whiskers", "caps", "fliers"]:
        for item in bp[element]:
            item.set(color="#444", linewidth=1.0)

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, fontsize=9.5, rotation=10, ha="center")
    ax.set_ylabel("Trip Duration (s)", fontsize=12)
    ax.set_xlabel("Scenario", fontsize=12)
    ax.set_title("Travel Time Distribution per Seed: All Scenarios (Var1–Var6)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    note = (f"Each box = one seed run ({SEEDS[0]}–{SEEDS[-1]}).  White line = median; box = IQR; whiskers = 1.5×IQR.\n"
            "Boxes within a scenario group show run-to-run variability; between-group differences reflect control strategy.")
    fig.text(0.5, -0.04, note, ha="center", fontsize=9, color="#333", style="italic")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_mean_speed(summary_data, out_path):
    fig, ax = plt.subplots(figsize=(13, 5))
    for label, (mean_s, std_s, _) in summary_data.items():
        t = mean_s.index
        ax.plot(t, mean_s, label=label, color=COLORS[label], linewidth=1.6, alpha=0.9)
        ax.fill_between(t, mean_s - std_s, mean_s + std_s, color=COLORS[label], alpha=0.15)

    ax.set_xlabel("Simulation Time (s)", fontsize=12)
    ax.set_ylabel("System Mean Speed (m/s)", fontsize=12)
    ax.set_title("System-Wide Mean Vehicle Speed Over Time  (mean ± 1 std, seeds 42–46)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(linestyle="--", alpha=0.35)

    note = ("Solid line = mean over 5 seeds; shaded band = ±1 std deviation.\n"
            "Periodic dips reflect red-light stop-waves; Var2 (roundabout) maintains the highest, steadiest flow.")
    fig.text(0.5, -0.05, note, ha="center", fontsize=9, color="#333", style="italic")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_queue_bar(queue_stats, out_path):
    labels    = list(queue_stats.keys())
    all_lanes = sorted(set().union(*[queue_stats[s][0].keys() for s in labels]))
    if not all_lanes:
        print("  No queue data — skipping."); return

    n   = len(labels)
    x   = np.arange(len(all_lanes))
    w   = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(12, len(all_lanes) * 1.6), 6))

    for i, lbl in enumerate(labels):
        means  = [queue_stats[lbl][0].get(ln, (0.0, 0.0))[0] for ln in all_lanes]
        stds   = [queue_stats[lbl][0].get(ln, (0.0, 0.0))[1] for ln in all_lanes]
        offset = (i - (n - 1) / 2) * w
        bars   = ax.bar(x + offset, means, w, yerr=stds, label=lbl,
                        color=COLORS[lbl], alpha=0.85,
                        error_kw=dict(ecolor="#222", capsize=2.5, linewidth=1.0),
                        edgecolor="white", linewidth=0.5)
        for bar, m in zip(bars, means):
            if m > 0.5:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.3,
                        f"{m:.0f}", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(all_lanes, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Max Queue Length (vehicles)", fontsize=12)
    ax.set_xlabel("Lane ID", fontsize=12)
    ax.set_title("Maximum Queue Length per Lane  (mean ± std, seeds 42–46)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8.5, ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    note = ("Bar = mean of per-seed max queue length; error bar = std across 5 seeds.\n"
            "Longer queues signal approach bottlenecks; Var2 (roundabout) eliminates fixed red-phase build-up.")
    fig.text(0.5, -0.07, note, ha="center", fontsize=9, color="#333", style="italic")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_approach_waiting(approach_stats_all, out_path):
    """
    Grouped bar chart: mean waiting time by approach for Var1, Var3, Var6.
    Each scenario has two bars (Kantstraße, Bleibtreustraße).
    """
    labels     = APPROACH_SCENARIOS
    approaches = ["Kantstraße", "Bleibtreustraße"]
    appr_colors = {"Kantstraße": "#2c7bb6", "Bleibtreustraße": "#d7191c"}

    x   = np.arange(len(labels))
    w   = 0.32
    fig, ax = plt.subplots(figsize=(9, 6))

    for i, appr in enumerate(approaches):
        means = [approach_stats_all[s][appr][0] for s in labels]
        stds  = [approach_stats_all[s][appr][1] for s in labels]
        offset = (i - 0.5) * w
        bars = ax.bar(x + offset, means, w, yerr=stds, label=appr,
                      color=appr_colors[appr], alpha=0.82,
                      error_kw=dict(ecolor="#222", capsize=4, linewidth=1.2),
                      edgecolor="white", linewidth=0.7)
        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + s + 0.3,
                    f"{m:.1f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl.replace(" (", "\n(") for lbl in labels], fontsize=10)
    ax.set_ylabel("Mean Waiting Time (s)", fontsize=12)
    ax.set_xlabel("Scenario", fontsize=12)
    ax.set_title("Per-Approach Mean Waiting Time: Kantstraße vs Bleibtreustraße\n"
                 "Var1 (Status Quo) · Var3 (Green-Split Opt.) · Var6 (Synergy, Max Split)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    note = ("Bar height = mean waiting time averaged over 5 seeds; error bar = std across seeds.\n"
            "Bleibtreustraße receives progressively less green time: Var1→16s, Var3→6s, Var6→5s (RiLSA floor).\n"
            "A disproportionate jump in Bleibtreustraße waiting from Var3→Var6 would signal diminishing returns.")
    fig.text(0.5, -0.10, note, ha="center", fontsize=9, color="#333", style="italic")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    trip_stats_all   = {}
    trip_dfs_all     = {}
    em_stats_all     = {}
    queue_stats_all  = {}
    summary_data     = {}
    approach_stats_all = {}

    for label, folder in SCENARIOS.items():
        print(f"Parsing {label} …")
        ts, dfs = tripinfo_stats_multi(folder)
        trip_stats_all[label] = ts
        trip_dfs_all[label]   = dfs
        em_stats_all[label]   = emissions_stats_multi(folder)
        queue_stats_all[label] = queue_stats_multi(folder)
        mean_s, std_s, raw    = summary_stats_multi(folder)
        summary_data[label]   = (mean_s, std_s, raw)
        if label in APPROACH_SCENARIOS:
            approach_stats_all[label] = approach_waiting_multi(folder)

    summary_mean_speeds = {lbl: summary_data[lbl][0] for lbl in SCENARIOS}
    print_table(trip_stats_all, em_stats_all, queue_stats_all, summary_mean_speeds)
    print_cycle_trend(trip_stats_all)
    print_approach_breakdown(approach_stats_all)

    print("Generating plots …")
    out = BASE
    plot_travel_time_boxplot(trip_dfs_all,   os.path.join(out, "plot_travel_time.png"))
    plot_mean_speed(summary_data,            os.path.join(out, "plot_mean_speed.png"))
    plot_queue_bar(queue_stats_all,          os.path.join(out, "plot_queue_lengths.png"))
    plot_approach_waiting(approach_stats_all, os.path.join(out, "plot_approach_waiting.png"))
    print("\nDone.")


if __name__ == "__main__":
    main()
