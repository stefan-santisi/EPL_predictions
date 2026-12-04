#!/usr/bin/env python3
"""
Premier League match predictor
  Data:     football-data.co.uk (free, no auth)
  Model:    XGBoost (falls back to RandomForest)
  Features: ELO ratings + rolling form (goals, xG, points)
  Output:   CSV of upcoming-fixture probabilities
"""

import os
import time
import random
import argparse
import warnings
import json
import numpy as np
import pandas as pd
import urllib.request
from tqdm import tqdm
from pathlib import Path
from datetime import date, timedelta

from joblib import Parallel, delayed
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, log_loss
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# XGBoost softmax output has sub-epsilon residuals that trigger this warning spuriously
warnings.filterwarnings("ignore", message="The y_prob values do not sum to one", category=UserWarning)

# ======== SCRAPER ========
# Data source: football-data.co.uk (free, no auth required)
# URL pattern: https://www.football-data.co.uk/mmz4281/{YYYY}/E0.csv
# where YYYY is e.g. "2425" for the 2024-25 season.

FD_BASE = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"


def _season_to_fd_code(season: str) -> str:
    """Convert '2024-2025' -> '2425'"""
    parts = season.split("-")
    return parts[0][-2:] + parts[1][-2:]


def _next_season(season: str) -> str:
    y1, y2 = int(season.split("-")[0]), int(season.split("-")[1])
    return f"{y1 + 1}-{y2 + 1}"


def scrape_season(season):
    code = _season_to_fd_code(season)
    url = FD_BASE.format(code=code)
    try:
        df = pd.read_csv(url, encoding="latin-1")
    except Exception as e:
        raise RuntimeError(f"Failed to fetch {url}: {e}")

    rename_map = {
        "HomeTeam": "Home",
        "AwayTeam": "Away",
        "FTHG":     "HomeGoals",
        "FTAG":     "AwayGoals",
    }
    if "HxG" in df.columns: rename_map["HxG"] = "Home_xG"
    if "AxG" in df.columns: rename_map["AxG"] = "Away_xG"

    df = df.rename(columns=rename_map)
    df = df[df["Home"].notna() & df["Away"].notna()].copy()

    # Date is DD/MM/YYYY on football-data.co.uk
    df["MatchDate"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce").dt.date
    df["Season"] = season

    if "Home_xG" not in df.columns: df["Home_xG"] = np.nan
    if "Away_xG" not in df.columns: df["Away_xG"] = np.nan

    df["Score"] = df.apply(
        lambda r: f"{int(r['HomeGoals'])}-{int(r['AwayGoals'])}"
        if pd.notna(r.get("HomeGoals")) and pd.notna(r.get("AwayGoals")) else "",
        axis=1,
    )

    keep = ["Season", "MatchDate", "Home", "Away", "HomeGoals", "AwayGoals", "Home_xG", "Away_xG", "Score"]
    return df[[c for c in keep if c in df.columns]].sort_values(["MatchDate", "Home", "Away"]).reset_index(drop=True)


# football-data.co.uk only lists played matches. The full schedule (with kick-off
# times and results so far) comes from fixturedownload.com, keyed by start year.
FIXTURE_FEED = "https://fixturedownload.com/feed/json/epl-{year}"
FEED_TEAM_NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham"}   # -> football-data.co.uk names


def scrape_fixture_list(season: str) -> pd.DataFrame:
    """Full season schedule: Season, MatchDate (UK local date), Home, Away."""
    url = FIXTURE_FEED.format(year=season.split("-")[0])
    try:
        # The feed refuses urllib's default User-Agent
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (sportspred)"})
        with urllib.request.urlopen(req, timeout=30) as r:
            feed = pd.DataFrame(json.load(r))
    except Exception as e:
        raise RuntimeError(f"Failed to fetch {url}: {e}")
    kickoff = pd.to_datetime(feed["DateUtc"], utc=True).dt.tz_convert("Europe/London")
    return pd.DataFrame({
        "Season": season,
        "MatchDate": kickoff.dt.date,
        "Home": feed["HomeTeam"].replace(FEED_TEAM_NAMES),
        "Away": feed["AwayTeam"].replace(FEED_TEAM_NAMES),
    })


def add_unplayed_fixtures(played: pd.DataFrame, season: str) -> pd.DataFrame:
    """Append the season's not-yet-played fixtures (blank scores) to its played matches.
    A fixture counts as played if that home/away pairing is already in `played`."""
    sched = scrape_fixture_list(season)
    unknown = set(sched[["Home", "Away"]].values.ravel()) - set(played[["Home", "Away"]].values.ravel())
    if len(played) and unknown:
        raise RuntimeError(f"Fixture-feed team names not in results data: {sorted(unknown)}; "
                           "extend FEED_TEAM_NAMES")
    done = set(zip(played["Home"], played["Away"]))
    todo = sched[[(h, a) not in done for h, a in zip(sched["Home"], sched["Away"])]].copy()
    if len(played) + len(todo) != len(sched):
        raise RuntimeError(f"{season}: {len(played)} played + {len(todo)} unplayed != {len(sched)} scheduled")
    todo["Score"] = ""
    out = pd.concat([played, todo], ignore_index=True)
    return out.sort_values(["MatchDate", "Home", "Away"]).reset_index(drop=True)


def scrape_many(seasons, try_next=True):
    """Scrape the given seasons. If try_next=True, also attempt the following season
    so that newly published fixture lists (with blank scores) are captured."""
    all_seasons = list(seasons)
    if try_next:
        all_seasons.append(_next_season(all_seasons[-1]))

    frames = []
    for s in tqdm(all_seasons, desc="Scraping seasons"):
        try:
            frames.append(scrape_season(s))
        except RuntimeError as e:
            tqdm.write(f"  skipped {s}: {e}")
        time.sleep(0.8 + random.random() * 0.6)

    if not frames:
        raise RuntimeError("No season data could be fetched.")
    return pd.concat(frames, ignore_index=True)


# ======== ELO ========
def elo_expected(r_a, r_b):
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


def elo_goal_margin_mult(margin, rdiff):
    if margin <= 1:
        g = 1.0
    elif margin == 2:
        g = 1.5
    else:
        g = (11.0 + margin) / 8.0
    return g * (2.2 / ((rdiff * 0.001) + 2.2))


def elo_match_points(hg, ag):
    if hg > ag: return 1.0, 0.0
    if hg < ag: return 0.0, 1.0
    return 0.5, 0.5


def compute_elo_features(
    df_matches: pd.DataFrame,
    base_rating: float = 1500.0,
    k_factor: float = 20.0,
    home_advantage: float = 60.0,
    carryover: bool = True,
    carryover_weight: float = 0.75,
):
    df = df_matches.sort_values(["Season", "MatchDate"]).copy()
    home_elo_pre, away_elo_pre = [], []
    last_season_ratings = {}

    for season in df["Season"].dropna().unique():
        mask = df["Season"] == season
        idxs = df.index[mask]
        teams = pd.unique(df.loc[mask, ["Home", "Away"]].values.ravel("K"))
        ratings = {t: base_rating for t in teams}

        if carryover and last_season_ratings:
            for t in teams:
                if t in last_season_ratings:
                    ratings[t] = carryover_weight * last_season_ratings[t] + (1.0 - carryover_weight) * base_rating

        for i in idxs:
            h, a = df.at[i, "Home"], df.at[i, "Away"]
            hg, ag = df.at[i, "HomeGoals"], df.at[i, "AwayGoals"]
            Rh, Ra = ratings.get(h, base_rating), ratings.get(a, base_rating)

            # record pre-match ratings (even if no score yet)
            home_elo_pre.append(Rh)
            away_elo_pre.append(Ra)

            # update only on finished matches
            if pd.notna(hg) and pd.notna(ag):
                sh, sa = elo_match_points(hg, ag)
                Eh = elo_expected(Rh + home_advantage, Ra)
                Ea = 1.0 - Eh
                margin = abs(int(hg) - int(ag))
                mult = elo_goal_margin_mult(margin if margin >= 1 else 1, abs(Rh - Ra))
                ratings[h] = Rh + k_factor * mult * (sh - Eh)
                ratings[a] = Ra + k_factor * mult * (sa - Ea)

        last_season_ratings = ratings.copy()

    df["home_elo_pre"] = home_elo_pre
    df["away_elo_pre"] = away_elo_pre
    df["elo_diff"] = df["home_elo_pre"] - df["away_elo_pre"]
    return df


# ======== FEATURES ========
def encode_result(row):
    hg, ag = row["HomeGoals"], row["AwayGoals"]
    if pd.isna(hg) or pd.isna(ag): return np.nan
    if hg > ag: return "H"
    if hg < ag: return "A"
    return "D"


def points_for(goals_for, goals_against):
    if pd.isna(goals_for) or pd.isna(goals_against): return np.nan
    if goals_for > goals_against: return 3
    if goals_for < goals_against: return 0
    return 1


def build_long_team_rows(df):
    home_rows = df.rename(columns={
        "Home": "Team", "Away": "Opponent",
        "HomeGoals": "GF", "AwayGoals": "GA",
        "Home_xG": "xGF", "Away_xG": "xGA",
    }).assign(HomeAway="H")

    away_rows = df.rename(columns={
        "Away": "Team", "Home": "Opponent",
        "AwayGoals": "GF", "HomeGoals": "GA",
        "Away_xG": "xGF", "Home_xG": "xGA",
    }).assign(HomeAway="A")

    long_df = pd.concat([home_rows, away_rows], ignore_index=True)
    long_df["Points"] = long_df.apply(lambda r: points_for(r["GF"], r["GA"]), axis=1)
    return long_df.sort_values(["Team", "MatchDate"]).reset_index(drop=True)


def add_rolling_features(long_df, n=5):
    chunks = []
    for team, g in long_df.groupby("Team", sort=False):
        g = g.sort_values("MatchDate").copy()
        for col in ["GF", "GA", "xGF", "xGA", "Points"]:
            g[f"roll_{col}_{n}"] = g[col].shift(1).rolling(n, min_periods=1).mean()
        g["prev_date"] = g["MatchDate"].shift(1)
        g["rest_days"] = (g["MatchDate"] - g["prev_date"]).dt.days
        g["rest_days"] = g["rest_days"].fillna(g["rest_days"].median())
        chunks.append(g)

    out = pd.concat(chunks, ignore_index=True)
    opp = out[["Team", "MatchDate",
               f"roll_GF_{n}", f"roll_GA_{n}", f"roll_xGF_{n}", f"roll_xGA_{n}", f"roll_Points_{n}"]].copy()
    opp = opp.rename(columns={
        "Team": "Opponent",
        f"roll_GF_{n}":     f"opp_roll_GF_{n}",
        f"roll_GA_{n}":     f"opp_roll_GA_{n}",
        f"roll_xGF_{n}":    f"opp_roll_xGF_{n}",
        f"roll_xGA_{n}":    f"opp_roll_xGA_{n}",
        f"roll_Points_{n}": f"opp_roll_Points_{n}",
    })
    out = out.merge(opp, on=["Opponent", "MatchDate"], how="left")

    roll_cols = [c for c in out.columns if c.startswith("roll_") or c.startswith("opp_roll_") or c == "rest_days"]
    for c in roll_cols:
        out[c] = out[c].fillna(out[c].median())
    return out


def pivot_match_level(long_with_feats, original_df):
    home = long_with_feats[long_with_feats["HomeAway"] == "H"].copy()
    away = long_with_feats[long_with_feats["HomeAway"] == "A"].copy()
    keep = [c for c in long_with_feats.columns if c.startswith(("roll_", "opp_roll_"))] + ["rest_days"]

    home_feats = home[["Season", "MatchDate", "Team", "Opponent"] + keep].add_prefix("home_")
    away_feats = away[["Season", "MatchDate", "Team", "Opponent"] + keep].add_prefix("away_")

    m = (original_df
         .merge(home_feats, left_on=["Season", "MatchDate", "Home", "Away"],
                right_on=["home_Season", "home_MatchDate", "home_Team", "home_Opponent"], how="left")
         .merge(away_feats, left_on=["Season", "MatchDate", "Home", "Away"],
                right_on=["away_Season", "away_MatchDate", "away_Opponent", "away_Team"], how="left"))

    drop_cols = [c for c in m.columns if c.endswith(("_Season", "_MatchDate", "_Team", "_Opponent"))]
    m = m.drop(columns=drop_cols)
    m["target"] = m.apply(encode_result, axis=1)
    return m


def build_feature_matrix(m, n=5):
    X = pd.DataFrame(index=m.index)
    bases = [
        f"roll_GF_{n}", f"roll_GA_{n}", f"roll_xGF_{n}", f"roll_xGA_{n}", f"roll_Points_{n}",
        f"opp_roll_GF_{n}", f"opp_roll_GA_{n}", f"opp_roll_xGF_{n}", f"opp_roll_xGA_{n}", f"opp_roll_Points_{n}",
        "rest_days",
    ]
    for base in bases:
        h, a = f"home_{base}", f"away_{base}"
        if h in m.columns and a in m.columns:
            X[f"diff_{base}"] = m[h].astype(float) - m[a].astype(float)
    X["elo_diff"] = m["elo_diff"].astype(float)
    return X


# ======== PIPELINE ========
def scrape_and_save(seasons, outdir, force=False):
    os.makedirs(outdir, exist_ok=True)
    path_all = Path(outdir) / "pl_fixtures_all.csv"
    if path_all.exists() and not force:
        print(f"  Using cached data: {path_all}  (pass --force to re-scrape)")
        return str(path_all)
    all_df = scrape_many(seasons)
    for s, sub in all_df.groupby("Season"):
        sub.to_csv(f"{outdir}/pl_fixtures_{s}.csv", index=False)
    all_df.to_csv(path_all, index=False)
    return str(path_all)


def load_and_engineer(csv_path, roll_n=5, elo_base=1500.0, elo_k=20.0, elo_ha=60.0, elo_carry=True, elo_carry_w=0.75):
    """csv_path: a fixtures CSV, or an already-loaded fixtures DataFrame."""
    df = csv_path.copy() if isinstance(csv_path, pd.DataFrame) else pd.read_csv(csv_path)
    df["MatchDate"] = pd.to_datetime(df["MatchDate"])

    df = compute_elo_features(
        df,
        base_rating=elo_base,
        k_factor=elo_k,
        home_advantage=elo_ha,
        carryover=elo_carry,
        carryover_weight=elo_carry_w,
    )

    long = build_long_team_rows(df)
    long_feats = add_rolling_features(long, n=roll_n)
    match_level = pivot_match_level(long_feats, df)

    for col in ["home_elo_pre", "away_elo_pre", "elo_diff"]:
        match_level[col] = df[col].values

    train_df = match_level[match_level["HomeGoals"].notna() & match_level["AwayGoals"].notna()].copy()
    future_df = match_level[match_level["HomeGoals"].isna() | match_level["AwayGoals"].isna()].copy()
    return train_df.sort_values("MatchDate"), future_df.sort_values(["MatchDate", "Home", "Away"])


def _normalize_proba(proba: np.ndarray) -> np.ndarray:
    """Clip negatives, then row-normalise so probabilities sum exactly to 1."""
    proba = np.clip(proba, 0.0, None)
    row_sums = proba.sum(axis=1, keepdims=True)
    out = proba / np.where(row_sums == 0, 1, row_sums)
    # Force exact summation to avoid sub-epsilon residuals triggering sklearn warnings
    out[:, -1] = 1.0 - out[:, :-1].sum(axis=1)
    return out


def _fit_and_score_fold(k, tr, va, X, y, y_str, classes, random_state):
    """Fit one CV fold's model and score it. Independent of other folds, so this
    can be dispatched to a separate process/thread per fold."""
    X_tr, X_va = X.iloc[tr], X.iloc[va]
    y_tr, y_va = y.iloc[tr], y.iloc[va]

    if HAS_XGB:
        model = XGBClassifier(
            n_estimators=600, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            objective="multi:softprob", random_state=random_state, tree_method="hist",
        )
    else:
        model = RandomForestClassifier(
            n_estimators=900, min_samples_leaf=2, random_state=random_state, n_jobs=1,
        )

    model.fit(X_tr, y_tr)
    proba = _normalize_proba(model.predict_proba(X_va))
    pred = classes[proba.argmax(axis=1)]
    acc = accuracy_score(y_str.iloc[va], pred)
    try:
        ll = log_loss(y_va, proba, labels=list(range(len(classes))))
    except Exception:
        ll = np.nan
    return k, va, proba, acc, ll


def time_series_cv(train_df, roll_n=5, splits=6, random_state=42, n_jobs=-1):
    classes = np.array(["A", "D", "H"])
    label_enc = {c: i for i, c in enumerate(classes)}
    y_str = train_df["target"]
    y = y_str.map(label_enc).astype(int)
    X = build_feature_matrix(train_df, n=roll_n)
    tscv = TimeSeriesSplit(n_splits=splits)
    oof_probs = np.full((len(X), len(classes)), np.nan)

    fold_args = list(enumerate(tscv.split(X), start=1))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_and_score_fold)(k, tr, va, X, y, y_str, classes, random_state)
        for k, (tr, va) in fold_args
    )
    results.sort(key=lambda r: r[0])

    rows = []
    for k, va, proba, acc, ll in results:
        oof_probs[va] = proba
        rows.append({"fold": k, "accuracy": acc, "log_loss": ll})

    # Only evaluate rows that appeared in at least one validation fold
    val_mask = ~np.isnan(oof_probs[:, 0])
    overall_acc = accuracy_score(y_str[val_mask], classes[oof_probs[val_mask].argmax(axis=1)])
    try:
        overall_ll = log_loss(y[val_mask], oof_probs[val_mask], labels=list(range(len(classes))))
    except Exception:
        overall_ll = np.nan

    return pd.DataFrame(rows), overall_acc, overall_ll, classes


def fit_final(train_df, roll_n=5, random_state=42):
    classes = np.array(["A", "D", "H"])
    label_enc = {c: i for i, c in enumerate(classes)}
    y = train_df["target"].map(label_enc).astype(int)
    X = build_feature_matrix(train_df, n=roll_n)
    if HAS_XGB:
        model = XGBClassifier(
            n_estimators=800, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            objective="multi:softprob", random_state=random_state, tree_method="hist",
        )
    else:
        model = RandomForestClassifier(
            n_estimators=1200, min_samples_leaf=2, random_state=random_state, n_jobs=-1,
        )
    model.fit(X, y)
    return model


def predict_upcoming(model, future_df, roll_n=5, classes=("A", "D", "H")):
    if future_df.empty:
        return pd.DataFrame(columns=["Season", "MatchDate", "Home", "Away",
                                     "home_elo", "away_elo", "elo_diff",
                                     "H%", "D%", "A%", "pick", "confidence"])
    Xf = build_feature_matrix(future_df, n=roll_n)
    proba = _normalize_proba(model.predict_proba(Xf))
    out = future_df[["Season", "MatchDate", "Home", "Away", "home_elo_pre", "away_elo_pre", "elo_diff"]].copy()
    out = out.rename(columns={"home_elo_pre": "home_elo", "away_elo_pre": "away_elo"})
    for i, c in enumerate(classes):
        out[f"{c}%"] = (proba[:, i] * 100).round(1)
    lbl = np.array(classes)[proba.argmax(axis=1)]
    mapping = {"H": "Home", "D": "Draw", "A": "Away"}
    out["pick"] = [mapping[v] for v in lbl]
    out["confidence"] = (proba.max(axis=1) * 100).round(1)
    return out.sort_values(["MatchDate", "confidence"], ascending=[True, False])


def _print_predictions(preds, title="Upcoming predictions"):
    show = ["MatchDate", "Home", "Away", "H%", "D%", "A%", "pick", "confidence"]
    show = [c for c in show if c in preds.columns]
    print(f"\n{title}:")
    print(preds[show].to_string(index=False))


# ======== CLI ========
def main():
    parser = argparse.ArgumentParser(
        description="Premier League match predictor (football-data.co.uk -> ELO + form -> XGB/RF)"
    )
    parser.add_argument("--seasons", nargs="+", required=True,
                        help="Seasons to train on, e.g. 2021-2022 2022-2023 2024-2025")
    parser.add_argument("--outdir", default="data", help="Directory for CSV outputs")
    parser.add_argument("--force", action="store_true",
                        help="Re-download data even if a cached file exists")
    parser.add_argument("--roll", type=int, default=5, help="Rolling window size for form features")
    parser.add_argument("--elo_base", type=float, default=1500.0)
    parser.add_argument("--elo_k", type=float, default=20.0)
    parser.add_argument("--elo_ha", type=float, default=60.0,
                        help="Home-advantage ELO boost applied to expected score")
    parser.add_argument("--elo_carry", action="store_true", default=True,
                        help="Carry ELO ratings across seasons (regressed to mean)")
    parser.add_argument("--no_elo_carry", dest="elo_carry", action="store_false")
    parser.add_argument("--elo_carry_w", type=float, default=0.75,
                        help="Weight toward last season's rating when carrying over (0–1)")
    parser.add_argument("--splits", type=int, default=6, help="TimeSeriesSplit CV folds")
    parser.add_argument("--n_jobs", type=int, default=-1,
                        help="Parallel workers for CV folds (-1 = all cores, 1 = sequential)")
    parser.add_argument("--skip_cv", action="store_true",
                        help="Skip cross-validation and go straight to fitting + predicting")
    parser.add_argument("--predict_next_week", action="store_true",
                        help="Also show/save a filtered view of fixtures in the next 7 days")
    args = parser.parse_args()

    print("==> Scraping football-data.co.uk ...")
    all_csv = scrape_and_save(args.seasons, args.outdir, force=args.force)
    print(f"    Saved to: {all_csv}")

    print("==> Engineering features (ELO + rolling form) ...")
    train_df, future_df = load_and_engineer(
        all_csv,
        roll_n=args.roll,
        elo_base=args.elo_base,
        elo_k=args.elo_k,
        elo_ha=args.elo_ha,
        elo_carry=args.elo_carry,
        elo_carry_w=args.elo_carry_w,
    )
    print(f"    Training rows: {len(train_df):,} | Upcoming fixtures: {len(future_df):,}")

    if not args.skip_cv:
        print("==> Time-series CV ...")
        cv_df, oof_acc, oof_ll, classes = time_series_cv(
            train_df, roll_n=args.roll, splits=args.splits, n_jobs=args.n_jobs
        )
        print(cv_df.to_string(index=False))
        print(f"\n    OOF Accuracy : {oof_acc:.3f}")
        if not np.isnan(oof_ll):
            print(f"    OOF Log-loss : {oof_ll:.3f}")
    else:
        classes = np.array(["A", "D", "H"])

    print("==> Fitting final model ...")
    model = fit_final(train_df, roll_n=args.roll)

    if future_df.empty:
        print("\nNo upcoming fixtures found (all scraped matches have scores).")
        print("Re-run once the new season fixture list is published on football-data.co.uk.")
        return

    print("==> Predicting upcoming fixtures ...")
    preds = predict_upcoming(model, future_df, roll_n=args.roll, classes=classes)
    outpath = Path(args.outdir) / "pl_upcoming_predictions.csv"
    preds.to_csv(outpath, index=False)
    print(f"    Saved: {outpath}")

    if args.predict_next_week:
        today = date.today()
        week_end = today + timedelta(days=7)
        mask = (
            (pd.to_datetime(preds["MatchDate"]).dt.date >= today) &
            (pd.to_datetime(preds["MatchDate"]).dt.date < week_end)
        )
        week_preds = preds.loc[mask].copy()
        if week_preds.empty:
            print(f"\nNo fixtures in the next 7 days ({today} → {week_end}).")
        else:
            out_week = Path(args.outdir) / "pl_upcoming_predictions_next7.csv"
            week_preds.to_csv(out_week, index=False)
            print(f"    Saved next-7-days: {out_week}")
            _print_predictions(week_preds, title=f"Next 7 days ({today} → {week_end})")
    else:
        _print_predictions(preds.head(20), title="Upcoming fixtures (first 20)")


if __name__ == "__main__":
    main()
