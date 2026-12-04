#!/usr/bin/env python3
"""
Fetch an in-progress season: results so far from football-data.co.uk plus the
remaining fixtures (blank scores) from fixturedownload.com. Writes
data/pl_fixtures_{season}.csv and replaces that season in data/pl_fixtures_all.csv.
Re-run whenever new results are in.
"""

import argparse

import pandas as pd

import prem
import season_sim as sim


def main():
    parser = argparse.ArgumentParser(description="Refresh the current season's results + fixtures")
    parser.add_argument("--season", default=sim.CURRENT)
    args = parser.parse_args()

    played = prem.scrape_season(args.season)
    season = prem.add_unplayed_fixtures(played, args.season)
    season[["HomeGoals", "AwayGoals"]] = season[["HomeGoals", "AwayGoals"]].astype("Int64")
    season.to_csv(sim.DATA_DIR / f"pl_fixtures_{args.season}.csv", index=False)

    all_path = sim.DATA_DIR / "pl_fixtures_all.csv"
    others = pd.read_csv(all_path, parse_dates=["MatchDate"])
    others = others[others["Season"] != args.season]
    season["MatchDate"] = pd.to_datetime(season["MatchDate"])
    out = pd.concat([others, season], ignore_index=True).sort_values(["Season", "MatchDate", "Home", "Away"])
    out["MatchDate"] = out["MatchDate"].dt.date
    out[["HomeGoals", "AwayGoals"]] = out[["HomeGoals", "AwayGoals"]].astype("Int64")   # 2, not 2.0, beside blanks
    out.to_csv(all_path, index=False)

    n_played = season["HomeGoals"].notna().sum()
    print(f"{args.season}: {n_played} played (last {season.loc[season.HomeGoals.notna(), 'MatchDate'].max().date()}), "
          f"{len(season) - n_played} to play  |  saved {all_path}")


if __name__ == "__main__":
    main()
