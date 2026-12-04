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
    parser.add_argument("--scenario", default=sim.HOLDOUT,
                        help="Season to simulate from its start, or '<season>@now' for the rest of it")
    parser.add_argument("--force", action="store_true", help="Retrain model / rebuild cached state")
    args = parser.parse_args()

    sim.prepare_state(args.scenario, force=args.force)
    t0 = time.perf_counter()
    sim.init_worker(args.scenario)
    res = sim.simulate_batch(args.simulations, args.seed, args.scenario)
    elapsed = time.perf_counter() - t0

    table = sim.summarize(res)
    suffix = "" if args.scenario == sim.HOLDOUT else "_" + args.scenario.replace("@", "_")
    out = sim.DATA_DIR / f"season_sim_single{suffix}.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\n{res['n']:,} simulations in {elapsed:.1f}s  |  saved {out}")
    with open(out.with_suffix(".json"), "w") as f:
        json.dump({"scenario": args.scenario, "n": res["n"], "seconds": elapsed, "table": table.to_dict("records")}, f, indent=2)


if __name__ == "__main__":
    main()
