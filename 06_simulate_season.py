#!/usr/bin/env python3
"""
Single-process baseline: replay the held-out season N times in one process
(vectorized with numpy across all simulations) and report title / top-4 /
relegation probabilities.
"""

import json
import argparse
import time

import season_sim as sim


def main():
    parser = argparse.ArgumentParser(description="Monte Carlo season simulator (single process)")
    parser.add_argument("--simulations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--force", action="store_true", help="Retrain model / rebuild cached state")
    args = parser.parse_args()

    sim.prepare_state(force=args.force)
    t0 = time.perf_counter()
    sim.init_worker()
    res = sim.simulate_batch(args.simulations, args.seed)
    elapsed = time.perf_counter() - t0

    table = sim.summarize(res)
    out = sim.DATA_DIR / "season_sim_single.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\n{res['n']:,} simulations in {elapsed:.1f}s  |  saved {out}")
    with open(sim.DATA_DIR / "season_sim_single.json", "w") as f:
        json.dump({"n": res["n"], "seconds": elapsed, "table": table.to_dict("records")}, f, indent=2)


if __name__ == "__main__":
    main()
