"""
Monte Carlo season simulator (shared engine)
  Plays out a season many times. Each simulated match draws H/D/A from the
  trained model, then a scoreline from the historical scorelines for that
  outcome; ELO and rolling form are updated along every simulated path, so
  later fixtures depend on earlier simulated results.

  A scenario names what is simulated:
    "2025-2026"      the whole season from its first match (pre-season odds)
    "2026-2027@now"  only the fixtures still to play; results so far are kept, and
                     the model, ELO and form use every match played up to now

  prepare_state()  -> train the model on matches before the simulated ones, cache model + state
  init_worker()    -> load cached model/state into this process (once)
  simulate_batch() -> run n replays, return mergeable per-team tallies
"""

import os
# One OpenMP thread per process, set before xgboost loads libgomp: N workers then use
# N cores, the 1-worker baseline uses exactly one, and idle OpenMP threads don't spin.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

import prem

DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_PATH = DATA_DIR / "sim_model.json"
STATE_PATH = DATA_DIR / "sim_state.pkl"

HOLDOUT = "2025-2026"
CURRENT = "2026-2027"

ROLL_N = 5
ELO_BASE, ELO_K, ELO_HA, ELO_CARRY_W = 1500.0, 20.0, 60.0, 0.75
FORM_COLS = ["GF", "GA", "Points"]   # xG only exists from 2026-27 on, so the model is trained without it


def parse_scenario(scenario: str):
    """'2026-2027@now' -> ('2026-2027', True); '2025-2026' -> ('2025-2026', False)."""
    season, _, mode = scenario.partition("@")
    if mode not in ("", "now"):
        raise ValueError(f"Unknown scenario {scenario!r}: use '<season>' or '<season>@now'")
    return season, mode == "now"


def scenario_paths(scenario: str = HOLDOUT):
    """Cached model + state for a scenario; the original holdout keeps its original file names."""
    if scenario == HOLDOUT:
        return MODEL_PATH, STATE_PATH
    tag = scenario.replace("@", "_")
    return DATA_DIR / f"sim_model_{tag}.json", DATA_DIR / f"sim_state_{tag}.pkl"


# ======== PREPARATION (run once, cached to disk) ========
def _final_elo(history: pd.DataFrame) -> dict:
    """End-of-history ratings, using the same update rule as prem.compute_elo_features."""
    rated = prem.compute_elo_features(history, ELO_BASE, ELO_K, ELO_HA, True, ELO_CARRY_W)
    ratings = {}
    for _, r in rated.iterrows():
        h, a, hg, ag = r["Home"], r["Away"], r["HomeGoals"], r["AwayGoals"]
        Rh, Ra = r["home_elo_pre"], r["away_elo_pre"]
        sh, sa = prem.elo_match_points(hg, ag)
        Eh = prem.elo_expected(Rh + ELO_HA, Ra)
        margin = abs(int(hg) - int(ag))
        mult = prem.elo_goal_margin_mult(margin if margin >= 1 else 1, abs(Rh - Ra))
        ratings[h] = Rh + ELO_K * mult * (sh - Eh)
        ratings[a] = Ra + ELO_K * mult * (sa - (1.0 - Eh))
    return ratings


def _match_key(df: pd.DataFrame) -> pd.Series:
    return df["Season"] + "|" + df["MatchDate"].astype(str) + "|" + df["Home"] + "|" + df["Away"]


def _season_table(m: pd.DataFrame) -> pd.DataFrame:
    """League table (Pts, GF, GA, GD; sorted) from played matches with Home/Away/HomeGoals/AwayGoals."""
    rows = []
    for side, other in (("Home", "Away"), ("Away", "Home")):
        gfc, gac = f"{side}Goals", f"{other}Goals"
        rows.append(pd.DataFrame({
            "Team": m[side], "P": 1, "GF": m[gfc].astype(int), "GA": m[gac].astype(int),
            "Pts": np.where(m[gfc] > m[gac], 3, np.where(m[gfc] == m[gac], 1, 0)),
        }))
    t = pd.concat(rows).groupby("Team").sum()
    t["GD"] = t["GF"] - t["GA"]
    return t.sort_values(["Pts", "GD", "GF"], ascending=False)


def prepare_state(scenario=HOLDOUT, csv_path=DATA_DIR / "pl_fixtures_all.csv", force=False):
    """Train the match model on every match before the simulated ones and cache
    everything the simulator needs. Deterministic, so every worker sees identical
    state. Rebuilt automatically when the scenario's played matches change."""
    season, in_progress = parse_scenario(scenario)
    model_path, state_path = scenario_paths(scenario)

    df = pd.read_csv(csv_path)
    df["MatchDate"] = pd.to_datetime(df["MatchDate"])
    # The model is xG-free: only the newest season has xG, too little to train on
    df[["Home_xG", "Away_xG"]] = np.nan
    played = df["HomeGoals"].notna() & df["AwayGoals"].notna()
    this = df["Season"] == season
    if not this.any():
        raise ValueError(f"No {season} matches in {csv_path}")

    known = (df["Season"] < season) | (this & played & in_progress)
    history = df[known].sort_values(["MatchDate", "Home", "Away"]).reset_index(drop=True)
    fixtures = df[this & ~known].sort_values(["MatchDate", "Home", "Away"]).reset_index(drop=True)
    if fixtures.empty:
        raise ValueError(f"{scenario}: no fixtures left to simulate")
    if not history.loc[history["Season"] < season, "HomeGoals"].notna().all():
        raise ValueError(f"{scenario}: an earlier season has unplayed matches")
    actual = df.loc[this & played, ["MatchDate", "Home", "Away", "HomeGoals", "AwayGoals"]].reset_index(drop=True)

    signature = (scenario, len(history), str(history["MatchDate"].max()), len(fixtures))
    if model_path.exists() and state_path.exists() and not force:
        with open(state_path, "rb") as f:
            if pickle.load(f).get("signature") == signature:
                return

    # Model: same features/hyperparameters as prem.py, trained only on matches before the simulated ones
    train_df, future_df = prem.load_and_engineer(df, roll_n=ROLL_N)
    model = prem.fit_final(train_df[_match_key(train_df).isin(set(_match_key(history)))], roll_n=ROLL_N)
    model.save_model(model_path)

    # Fixture features as prem.py builds them; columns we never simulate (rest days) are kept as-is
    full = pd.concat([train_df, future_df], ignore_index=True)
    hold = full.set_index(_match_key(full)).loc[_match_key(fixtures)]
    X_hold = prem.build_feature_matrix(hold.reset_index(drop=True), n=ROLL_N)

    teams = sorted(pd.unique(fixtures[["Home", "Away"]].values.ravel("K")))
    tidx = {t: i for i, t in enumerate(teams)}

    # Starting ELO: current ratings mid-season, else season-start ratings with prem.py's carryover rule
    last = _final_elo(history)
    if in_progress:
        elo0 = np.array([last.get(t, ELO_BASE) for t in teams])
    else:
        elo0 = np.array([ELO_CARRY_W * last[t] + (1 - ELO_CARRY_W) * ELO_BASE if t in last else ELO_BASE
                         for t in teams])

    # Table so far (all zeros when simulating from the first match)
    table0 = _season_table(actual).reindex(teams).fillna(0) if in_progress and len(actual) else \
        pd.DataFrame(0, index=teams, columns=["Pts", "GF", "GA"])

    # Rolling-form buffers: last ROLL_N results per team (form carries across seasons in prem.py)
    long_hist = prem.build_long_team_rows(history)
    long_feats = prem.add_rolling_features(long_hist, n=ROLL_N)
    form_fill = np.array([long_feats[f"roll_{c}_{ROLL_N}"].median() for c in FORM_COLS])
    form0 = np.zeros((len(teams), ROLL_N, len(FORM_COLS)))
    count0 = np.zeros(len(teams), dtype=np.int64)
    for t, i in tidx.items():
        past = long_hist[long_hist["Team"] == t].sort_values("MatchDate").tail(ROLL_N)
        if len(past):
            form0[i, :len(past)] = past[FORM_COLS].to_numpy(float)
            count0[i] = len(past)

    # Empirical scorelines per outcome (A, D, H), sampled after the outcome is drawn
    scorelines = {}
    for code, sel in [(0, history["HomeGoals"] < history["AwayGoals"]),
                      (1, history["HomeGoals"] == history["AwayGoals"]),
                      (2, history["HomeGoals"] > history["AwayGoals"])]:
        counts = history.loc[sel].groupby(["HomeGoals", "AwayGoals"]).size()
        goals = np.array(counts.index.tolist(), dtype=np.int64)
        scorelines[code] = (goals, (counts / counts.sum()).to_numpy())

    dates = fixtures["MatchDate"].to_numpy()
    rounds = [np.flatnonzero(dates == d) for d in np.unique(dates)]

    state = {
        "teams": teams,
        "home": fixtures["Home"].map(tidx).to_numpy(),
        "away": fixtures["Away"].map(tidx).to_numpy(),
        "rounds": rounds,
        "X_base": X_hold.to_numpy(np.float64),
        "feature_names": list(X_hold.columns),
        "elo0": elo0,
        "form0": form0,
        "count0": count0,
        "form_fill": form_fill,
        "scorelines": scorelines,
        "pts0": table0["Pts"].to_numpy(np.int64),
        "gf0": table0["GF"].to_numpy(np.int64),
        "ga0": table0["GA"].to_numpy(np.int64),
        "actual": actual,                       # the season's played matches (all of them, once it's over)
        "fixtures": fixtures[["MatchDate", "Home", "Away"]].copy(),
        "scenario": scenario,
        "signature": signature,
    }
    with open(state_path, "wb") as f:
        pickle.dump(state, f)


# ======== PER-WORKER STATE ========
_booster = None
_state = None


def init_worker(scenario=HOLDOUT):
    """Load model + state once per process. Each worker predicts single-threaded,
    so N workers use N cores and the 1-worker baseline uses exactly one."""
    global _booster, _state
    model_path, state_path = scenario_paths(scenario)
    model = XGBClassifier()
    model.load_model(model_path)
    _booster = model.get_booster()
    _booster.set_param({"nthread": 1})
    with open(state_path, "rb") as f:
        _state = pickle.load(f)
    _state.setdefault("scenario", scenario)


# ======== SIMULATION ========
def _form_means(form, count, fill):
    """Mean of each team's last min(count, ROLL_N) results; median fill when no history."""
    k = np.minimum(count, ROLL_N)
    sums = form.sum(axis=3)                                  # (n, T, C) — unused slots are zero
    means = sums / np.maximum(k, 1)[None, :, None]
    means[:, k == 0, :] = fill
    return means


def simulate_batch(n_simulations: int, seed: int, scenario=HOLDOUT) -> dict:
    """Runs n_simulations replays of the scenario's fixtures and returns per-team
    point totals / champion counts for just this batch."""
    if _state is None or _state["scenario"] != scenario:
        init_worker(scenario)
    s = _state
    rng = np.random.default_rng(seed)
    n, T = n_simulations, len(s["teams"])
    names = s["feature_names"]
    col = {c: names.index(c) for c in names}

    elo = np.repeat(s["elo0"][None, :], n, axis=0)
    form = np.repeat(s["form0"][None].transpose(0, 1, 3, 2), n, axis=0)   # (n, T, C, ROLL_N)
    count = s["count0"].copy()
    slot = count % ROLL_N
    zeros = np.zeros(T, dtype=np.int64)   # states cached before mid-season support have no table so far
    pts = np.repeat(s.get("pts0", zeros)[None, :], n, axis=0)
    gf = np.repeat(s.get("gf0", zeros)[None, :], n, axis=0)
    ga = np.repeat(s.get("ga0", zeros)[None, :], n, axis=0)
    sim_ix = np.arange(n)[:, None]

    for rnd in s["rounds"]:
        h, a = s["home"][rnd], s["away"][rnd]
        k = len(rnd)

        means = _form_means(form, count, s["form_fill"])        # (n, T, C)
        X = np.repeat(s["X_base"][rnd][None].astype(np.float32), n, axis=0)   # (n, k, F); f32 predicts ~30% faster
        X[..., col["elo_diff"]] = elo[:, h] - elo[:, a]
        for ci, c in enumerate(FORM_COLS):
            d = means[:, h, ci] - means[:, a, ci]
            X[..., col[f"diff_roll_{c}_{ROLL_N}"]] = d
            X[..., col[f"diff_opp_roll_{c}_{ROLL_N}"]] = -d

        proba = _booster.inplace_predict(X.reshape(n * k, -1)).reshape(n, k, 3)
        proba /= proba.sum(axis=2, keepdims=True)
        u = rng.random((n, k, 1))
        outcome = (u > np.cumsum(proba, axis=2)).sum(axis=2).clip(max=2)   # 0=A, 1=D, 2=H

        hg = np.empty((n, k), dtype=np.int64)
        ag = np.empty((n, k), dtype=np.int64)
        for code, (goals, p) in s["scorelines"].items():
            m = outcome == code
            pick = goals[rng.choice(len(p), size=m.sum(), p=p)]
            hg[m], ag[m] = pick[:, 0], pick[:, 1]

        # ELO update (same rule as prem.compute_elo_features), vectorized over sims
        Rh, Ra = elo[:, h], elo[:, a]
        sh = np.where(hg > ag, 1.0, np.where(hg < ag, 0.0, 0.5))
        Eh = 1.0 / (1.0 + 10 ** ((Ra - (Rh + ELO_HA)) / 400.0))
        margin = np.abs(hg - ag)
        g = np.where(margin <= 1, 1.0, np.where(margin == 2, 1.5, (11.0 + margin) / 8.0))
        mult = g * (2.2 / ((np.abs(Rh - Ra) * 0.001) + 2.2))
        elo[:, h] = Rh + ELO_K * mult * (sh - Eh)
        elo[:, a] = Ra + ELO_K * mult * ((1.0 - sh) - (1.0 - Eh))

        # Table + rolling-form update
        hp = np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
        ap = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
        pts[:, h] += hp; pts[:, a] += ap
        gf[:, h] += hg; gf[:, a] += ag
        ga[:, h] += ag; ga[:, a] += hg
        form[sim_ix, h[None, :], :, slot[h][None, :]] = np.stack([hg, ag, hp], axis=2)
        form[sim_ix, a[None, :], :, slot[a][None, :]] = np.stack([ag, hg, ap], axis=2)
        count[h] += 1; count[a] += 1
        slot[h] = (slot[h] + 1) % ROLL_N; slot[a] = (slot[a] + 1) % ROLL_N

    # Final positions: points, then goal difference, then goals scored
    key = pts * 1_000_000 + (gf - ga + 1000) * 1000 + gf
    order = np.argsort(-key, axis=1, kind="stable")
    position = np.empty_like(order)
    position[sim_ix, order] = np.arange(T)[None, :]

    pos_counts = np.zeros((T, T), dtype=np.int64)
    np.add.at(pos_counts, (np.broadcast_to(np.arange(T), (n, T)), position), 1)
    return {
        "n": n,
        "teams": s["teams"],
        "points_sum": pts.sum(axis=0),
        "points_sq_sum": (pts.astype(np.float64) ** 2).sum(axis=0),
        "position_counts": pos_counts,          # [team, position] -> count, position 0 = champion
    }


def merge_results(parts: list) -> dict:
    out = {"n": sum(p["n"] for p in parts), "teams": parts[0]["teams"]}
    for k in ("points_sum", "points_sq_sum", "position_counts"):
        out[k] = sum(p[k] for p in parts)
    return out


def summarize(res: dict) -> pd.DataFrame:
    n, pc = res["n"], res["position_counts"]
    mean = res["points_sum"] / n
    df = pd.DataFrame({
        "Team": res["teams"],
        "xPts": mean.round(1),
        "Pts_sd": np.sqrt(np.maximum(res["points_sq_sum"] / n - mean ** 2, 0)).round(1),
        "Title%": (100 * pc[:, 0] / n).round(2),
        "Top4%": (100 * pc[:, :4].sum(axis=1) / n).round(2),
        "Relegation%": (100 * pc[:, -3:].sum(axis=1) / n).round(2),
        "AvgPos": ((pc * np.arange(1, pc.shape[1] + 1)).sum(axis=1) / n).round(2),
    })
    return df.sort_values(["xPts", "Title%"], ascending=False).reset_index(drop=True)


def actual_table(scenario=HOLDOUT) -> pd.DataFrame:
    """The real table from the scenario season's played matches: final for a finished
    season, the current standings for one in progress."""
    with open(scenario_paths(scenario)[1], "rb") as f:
        return _season_table(pickle.load(f)["actual"])
