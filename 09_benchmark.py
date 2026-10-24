#!/usr/bin/env python3
"""
Benchmark + correctness check for the parallel season simulator.
  1. Correctness: single-process vs parallel at the same total simulation
     count; title/top-4/relegation probabilities must agree within Monte Carlo
     noise (two-proportion z-scores).
  2. Speed: wall-clock time (time.perf_counter, end to end: pool start-up,
     per-worker model load, simulation, merge) at 1, 2, 4, 8 ... workers.
  Writes data/benchmark_results.json and data/benchmark_speedup_chart.png.
"""

import os
import json
import time
import argparse
import importlib
import statistics

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import season_sim as sim

parallel = importlib.import_module("08_parallel_simulate")

SERIES_BLUE = "#2a78d6"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def worker_counts(max_workers):
    counts, w = [], 1
    while w < max_workers:
        counts.append(w)
        w *= 2
    return counts + [max_workers]


def correctness_check(n, seed, workers, start_method):
    sim.init_worker()
    single = sim.simulate_batch(n, seed + 10_000)      # different seed: an independent sample
    par = parallel.run_parallel(n, workers, seed, start_method)
    report = {"simulations_each": n, "workers": workers, "metrics": {}}
    for name, sl in (("title", slice(0, 1)), ("top4", slice(0, 4)), ("relegation", slice(-3, None))):
        p1 = single["position_counts"][:, sl].sum(axis=1) / n
        p2 = par["position_counts"][:, sl].sum(axis=1) / n
        pooled = (p1 + p2) / 2
        se = np.sqrt(np.maximum(pooled * (1 - pooled) * 2 / n, 1e-12))
        z = np.where(pooled > 0, np.abs(p1 - p2) / se, 0.0)
        worst = int(np.argmax(np.abs(p1 - p2)))
        report["metrics"][name] = {
            "max_abs_diff_pp": round(float(100 * np.abs(p1 - p2).max()), 2),
            "max_abs_diff_team": single["teams"][worst],
            "max_z": round(float(z.max()), 2),
            "teams_with_z_gt_3": int((z > 3).sum()),
        }
    xp1, xp2 = single["points_sum"] / n, par["points_sum"] / n
    report["metrics"]["expected_points"] = {"max_abs_diff": round(float(np.abs(xp1 - xp2).max()), 2)}
    # With 20 teams x 3 metrics, |z| <= 3 everywhere is what agreement within noise looks like
    report["passed"] = all(m.get("teams_with_z_gt_3", 0) == 0 for m in report["metrics"].values())
    report["single_process_table"] = sim.summarize(single).to_dict("records")
    report["parallel_table"] = sim.summarize(par).to_dict("records")
    return report


def time_config(total, workers, seed, start_method, repeats):
    times = []
    for r in range(repeats):
        t0 = time.perf_counter()
        parallel.run_parallel(total, workers, seed + 100 * r, start_method)
        times.append(time.perf_counter() - t0)
    return times


def plot(rows, path):
    w = [r["workers"] for r in rows]
    s = [r["speedup"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    ax.plot(w, w, linestyle=(0, (4, 3)), color=INK_2, linewidth=1.2, label="Ideal (linear)")
    ax.plot(w, s, color=SERIES_BLUE, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2, label="Measured")
    ax.annotate(f"{s[-1]:.1f}x", (w[-1], s[-1]), textcoords="offset points", xytext=(8, -4),
                color=INK, fontsize=10)
    ax.set_xticks(w)
    ax.set_xlabel("Worker processes", color=INK_2)
    ax.set_ylabel("Speedup vs 1 worker", color=INK_2)
    ax.set_title("Parallel Monte Carlo speedup", color=INK, loc="left", fontsize=12)
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)
    ax.legend(frameon=False, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)


def main():
    cpus = os.cpu_count()
    parser = argparse.ArgumentParser(description="Benchmark the parallel season simulator")
    parser.add_argument("--total-simulations", type=int, default=2400)
    parser.add_argument("--max-workers", type=int, default=cpus)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--check-simulations", type=int, default=4000)
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--start-method", default="forkserver",
                        choices=["forkserver", "spawn"])
    args = parser.parse_args()

    sim.prepare_state()
    out = {"cpu_count": cpus, "start_method": args.start_method,
           "total_simulations": args.total_simulations, "repeats": args.repeats}

    t0 = time.perf_counter(); sim.init_worker()
    out["init_worker_seconds"] = round(time.perf_counter() - t0, 3)

    if not args.skip_check:
        print(f"==> Correctness check ({args.check_simulations:,} sims each) ...")
        out["correctness"] = correctness_check(args.check_simulations, args.seed, cpus, args.start_method)
        for k, v in out["correctness"]["metrics"].items():
            print(f"    {k:16s} {v}")
        print(f"    passed: {out['correctness']['passed']}")

    # Start the forkserver once before timing, so the 1-worker run doesn't pay a one-off cost the others skip
    parallel.run_parallel(args.max_workers, args.max_workers, args.seed, args.start_method)

    print(f"==> Timing {args.total_simulations:,} sims, worker counts {worker_counts(args.max_workers)} ...")
    rows = []
    for w in worker_counts(args.max_workers):
        times = time_config(args.total_simulations, w, args.seed, args.start_method, args.repeats)
        rows.append({"workers": w, "times": [round(t, 3) for t in times],
                     "median_seconds": round(statistics.median(times), 3)})
        print(f"    {w:3d} workers: median {rows[-1]['median_seconds']:.2f}s  {rows[-1]['times']}")
    for r in rows:
        r["speedup"] = round(rows[0]["median_seconds"] / r["median_seconds"], 2)
        r["efficiency"] = round(r["speedup"] / r["workers"], 2)
    out["timings"] = rows

    with open(sim.DATA_DIR / "benchmark_results.json", "w") as f:
        json.dump(out, f, indent=2)
    plot(rows, sim.DATA_DIR / "benchmark_speedup_chart.png")
    print("\n workers  seconds  speedup  efficiency")
    for r in rows:
        print(f" {r['workers']:7d}  {r['median_seconds']:7.2f}  {r['speedup']:6.2f}x  {r['efficiency']:9.2f}")
    print(f"\nSaved {sim.DATA_DIR / 'benchmark_results.json'} and benchmark_speedup_chart.png")


if __name__ == "__main__":
    main()
