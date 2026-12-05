#!/usr/bin/env python3
"""Undervisited Radar: rank the next breakout games (make.fun).

For each snapshot (a JSON file of games with daily_visit history), predict
which currently under-visited games (visits < 25000) will reach 100000 total
visits within 30 days, and rank the most promising ones.

Method
------
Log-multiple ridge model, fitted offline on the 12 practice snapshots and
embedded below.  For every eligible game the model predicts

    log(mult)  =  log( future_30d_visits / (30 * recent_level) )

from a feature vector built from the game's own visit history (recent level,
log visits, age, log-growth slope, recent slope, acceleration, favorites
share, session length, spike, gap to the 100000 target, maturity, 7-day vs
3-day level ratio, trailing zero-days) plus the platform-wide drift (the
trimmed mean log-slope of the snapshot's established games), which carries
the week type: a quiet week, a normal week, a viral week, or a dead week.

Games are split into three age groups by their number of active days
(<=1: just launched, <=4: ramping, else established) and each group gets its
own ridge model, because launch games behave differently from established
ones.  The breakout probability is

    P(breakout) = Phi( (mu - log(need)) / sd )

with need = (100000 - visits) / (30 * recent_level) and sd the model's
residual scale, so a game is picked when its expected growth multiple
exceeds the multiple it needs.

The list length is chosen from the platform drift, which identifies the
week type: dead weeks get an empty list, quiet weeks 3 picks, normal weeks
6, viral weeks 10 (capped at the number of candidates and at 10).

Deterministic, standard library only.
"""
import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BREAK_AT = 100000.0        # visits that make a game a "breakout"
VISITS_CAP = 25000.0      # only games below this are eligible
HORIZON_DAYS = 30.0       # forecast window
MIN_LEVEL = 0.5           # floor for the recent level (visits/day)

# Feature order of the embedded models (see _FEATURES below).
FEATURES = (
    "log_l3", "log_visits", "log_age", "slope", "rslope", "accel",
    "fshare", "sess", "drift", "spike_hi", "logneed", "maturity",
    "l7ratio", "zeros3",
)

# Ridge models, one per age group.  beta[0] is the intercept, the rest map
# onto FEATURES in order.  Fitted on all 12 practice snapshots (ridge, alpha
# = 1, no penalty on the intercept); sd is the residual scale used to turn a
# predicted log-multiple into a breakout probability.
MODELS = {
    "L1": {  # just launched: <= 1 active day
        "beta": (
            1.0170451958, -0.0601793839724, -0.0601793839723, 0.0,
            0.0, 0.0, 0.0, 0.320852917349, 0.641730267472, 0.285878537864,
            0.0, 0.0792437486792, 0.0, 0.0,
        ),
        "sd": 0.967913362517,
    },
    "L2": {  # ramping: 2-4 active days
        "beta": (
            -0.776530235009, 0.122524791244, -0.198238596854,
            0.712603819628, 0.789027315834, 0.789027315834, 0.153437348712,
            0.497369529439, 0.303837870721, 0.100846069333, -0.0145424760249,
            0.134481197195, -0.320763388099, -0.3207633881, 0.422511334986,
        ),
        "sd": 0.902346990508,
    },
    "E": {  # established: >= 5 active days
        "beta": (
            -1.53932344063, 0.113934041963, 0.0492585742414,
            0.0181298139602, 4.20830255417, -0.15164128255,
            0.632629492676, 1.01743399178, 0.086210954921, 0.0507948785797,
            0.0249431323914, 0.16988482299, -0.0646754677678, -1.07561354203,
            0.0,
        ),
        "sd": 0.587955871603,
    },
}

# Week type by platform drift -> list length.  The drift of the practice
# snapshots: dead weeks ~ -0.023, quiet ~ -0.008, normal ~ +0.002, viral
# ~ +0.027; the thresholds sit between the clusters.
K_BY_DRIFT = (
    (-0.015, 0),    # dead week: no expected breakout, empty list
    (-0.001, 3),    # quiet week: a breakout or two
    (0.015, 6),     # normal week: several breakouts
    (float("inf"), 10),  # viral week: many breakouts, list them all
)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _mean(xs):
    """Arithmetic mean of a non-empty list (0.0 for an empty one)."""
    return sum(xs) / len(xs) if xs else 0.0


def _ols_slope(ys):
    """Ordinary least-squares slope of ys against 0, 1, 2, ..."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(range(n), ys))
    den = sum((x - mx) ** 2 for x in range(n))
    return num / den if den else 0.0


def _norm_cdf(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _daily(g):
    """Daily-visit series as floats, oldest first."""
    return [float(v) for v in (g.get("daily_visits") or [])]


def _platform_drift(games):
    """Trimmed mean log-slope of the established (ineligible) games.

    Negative => the platform is cooling off (quiet or dead week),
    positive => it is heating up (viral week).
    """
    slopes = []
    for g in games:
        if g.get("visits", 0) < VISITS_CAP:
            continue  # established games only: they carry the platform trend
        dv = _daily(g)
        if len(dv) < 3:
            continue
        slopes.append(_ols_slope([math.log(v + 1.0) for v in dv]))
    if not slopes:
        return 0.0
    slopes.sort()
    k = max(1, len(slopes) // 5)
    trimmed = slopes[k:len(slopes) - k] if len(slopes) >= 5 else slopes
    return _mean(trimmed)


def _features(g, drift):
    """Feature vector of one game, matching the offline fit exactly."""
    dv = _daily(g)
    n = len(dv)
    visits = float(g.get("visits", 0))

    # Active window: drop the leading zero (pre-release) days.
    first_pos = 0
    while first_pos < n and dv[first_pos] <= 0:
        first_pos += 1
    act = dv[first_pos:] if first_pos < n else [0.0]
    nact = sum(1 for v in dv if v > 0)

    # Robust recent level: last-3-day mean, capped at 1.8x the median of the
    # positive days among the last 7 (guards against one-off spikes).
    tail7 = [v for v in dv[-7:] if v > 0]
    med7 = sorted(tail7)[len(tail7) // 2] if tail7 else 0.0
    if med7 > 0:
        cap = 1.8 * med7
        l3 = _mean([min(v, cap) for v in dv[-3:]]) if dv else 0.0
    else:
        l3 = _mean(dv[-3:]) if dv else 0.0

    l7 = _mean(dv[-7:]) if n >= 7 else (_mean(dv) if dv else 0.0)

    ys = [math.log(v + 1.0) for v in act]
    slope = _ols_slope(ys)
    rslope = _ols_slope(ys[-5:]) if len(ys) >= 5 else slope
    accel = (_ols_slope(ys[-3:]) if len(ys) >= 3 else slope) - (
        _ols_slope(ys[-6:-3]) if len(ys) >= 6 else slope)

    peak = max(dv) if dv else 0.0
    spike = peak / max(1.0, med7)
    zeros3 = sum(1 for v in dv[-3:] if v <= 0)

    favorites = float(g.get("favorites", 0))
    group = "L1" if nact <= 1 else ("L2" if nact <= 4 else "E")
    level = max(l3, MIN_LEVEL)
    need = (BREAK_AT - visits) / (HORIZON_DAYS * level)

    return {
        "group": group,
        "visits": visits,
        "need": need,
        "log_l3": math.log(max(l3, MIN_LEVEL)),
        "log_visits": math.log(max(visits, 1.0)),
        "log_age": math.log(max(float(g.get("days_since_release", 1)), 1.0)),
        "slope": slope,
        "rslope": rslope,
        "accel": accel,
        "fshare": favorites / max(1.0, visits),
        "sess": float(g.get("avg_session_min", 0)) / 10.0,
        "drift": drift * 100.0,
        "spike_hi": max(0.0, spike - 2.0),
        "logneed": math.log(max(need, 0.001)),
        "maturity": math.log(max(visits / level, 1.0)),
        "l7ratio": math.log(max(l7 / max(l3, 1e-9), 0.05)),
        "zeros3": float(zeros3),
    }


def _breakout_probability(f):
    """P(final 30-day visits >= 100000) under the embedded ridge model."""
    model = MODELS[f["group"]]
    mu = model["beta"][0]
    for name, coef in zip(FEATURES, model["beta"][1:]):
        mu += coef * f[name]
    z = (mu - math.log(max(f["need"], 1e-9))) / model["sd"]
    return _norm_cdf(z)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def _list_length(drift, n_candidates):
    """How many games to list, from the platform drift (week type)."""
    for bound, k in K_BY_DRIFT:
        if drift < bound:
            return max(0, min(k, 10, n_candidates))
    return 0


def rank_snapshot(snapshot):
    """Rank one snapshot's eligible games by breakout chance."""
    games = snapshot.get("games") or []
    drift = _platform_drift(games)

    scored = []
    for g in games:
        if g.get("visits", 0) >= VISITS_CAP:
            continue
        f = _features(g, drift)
        scored.append((-_breakout_probability(f), str(g.get("id")), f))

    # Deterministic order: probability desc, then id asc.
    scored.sort(key=lambda t: (t[0], t[1]))

    k = _list_length(drift, len(scored))
    return [gid for _, gid, _ in scored[:k]]


def _process_one(in_path, out_path):
    """Read one snapshot, write its ranked output."""
    with open(in_path) as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    with open(out_path, "w") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return ranked


def main(argv=None):
    argv = argv if argv is not None else sys.argv
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        _process_one(os.path.join(in_dir, name),
                     os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
