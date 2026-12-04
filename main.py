#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of game ids (at most 10, each under 25,000 total visits) most likely to pass
100,000 visits within the following 30 days.

Run by the make.fun program/v1 harness: the snapshot is mounted at
/input/<id>.in and the answer goes to /output/<id>.out (or
$MAKEFUN_OUTPUT_DIR/<id>.out). Standard input is closed and standard output
is not read, so this program finds its input file under /input and writes
its output file under /output. For local testing it also accepts
`main.py <input> [output]`.

Method
------
A ridge regression fitted on the 12 public practice snapshots predicts each
eligible game's log future 30-day visits from its 14-day history, its
favorites share and its session length. The predicted future is compared with
the visits still needed to reach 100,000 (a z-score under the regression's
residual spread), which ranks the games. Two platform-level signals decide
how many games to list: the drift of total daily visits across the whole
snapshot tells a week where nothing breaks out (output an empty list) from
quiet, normal and viral weeks, which get shortlists of 3, 6 and 10 games.
The model was fitted offline on the practice snapshots only; no network,
no randomness, no wall clock: the same input always yields the same bytes.

Pure standard library, deterministic, well inside the 2-second cap.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted model: ridge regression of log(future 30-day visits) on the features
# below, fitted on the 12 public practice snapshots (2,325 eligible games).
# Standardised with MU / SD; RESID_STD is the residual standard deviation.
# ---------------------------------------------------------------------------
INTERCEPT = 8.0082
RESID_STD = 0.6849

FEATURES = [
    "log_last3", "log_med5", "log_last1", "log_last7", "log_visits",
    "slope7", "slope14", "slope3", "log_fav", "log_sess", "log_age",
    "nz", "inc7", "inc5", "inc14", "run", "spike", "sustain", "g37",
    "g77", "last3_over_need", "med5_over_need", "cv7", "last_over_med6",
    "log_geomean3", "slope_fav", "inc_med", "slope_sess", "young",
    "fav_young", "sess_young", "log_proj_flat", "log_proj_g",
    "log_proj3_g", "log_projnz_g", "log_proj_decay", "log_nz_rate",
    "log_need", "level_x_slope", "inc_x_level", "fav_x_level",
]

COEF = {
    "log_last3": -0.2687,
    "log_med5": 0.9004,
    "log_last1": 0.6699,
    "log_last7": -0.0406,
    "log_visits": -0.1193,
    "slope7": 0.0366,
    "slope14": -0.7634,
    "slope3": 0.1989,
    "log_fav": 0.0755,
    "log_sess": 0.0558,
    "log_age": -0.0605,
    "nz": -0.6489,
    "inc7": -0.4674,
    "inc5": 0.0824,
    "inc14": 0.3773,
    "run": -0.0015,
    "spike": -0.0385,
    "sustain": 0.0813,
    "g37": 0.5043,
    "g77": 0.3237,
    "last3_over_need": -0.1739,
    "med5_over_need": -0.004,
    "cv7": -0.4122,
    "last_over_med6": 0.0507,
    "log_geomean3": -0.1846,
    "slope_fav": 0.1428,
    "inc_med": 0.2675,
    "slope_sess": 0.0228,
    "young": -0.2229,
    "fav_young": 0.0974,
    "sess_young": 0.1623,
    "log_proj_flat": -0.0593,
    "log_proj_g": -0.2945,
    "log_proj3_g": 0.3231,
    "log_projnz_g": 0.5447,
    "log_proj_decay": -0.2174,
    "log_nz_rate": 0.0414,
    "log_need": -0.0707,
    "level_x_slope": -0.2209,
    "inc_x_level": 0.2675,
    "fav_x_level": -0.0729,
}

MU = {
    "log_last3": 4.7122,
    "log_med5": 4.3511,
    "log_last1": 4.7275,
    "log_last7": 4.6248,
    "log_visits": 8.0603,
    "slope7": 0.1791,
    "slope14": 0.1235,
    "slope3": 0.1715,
    "log_fav": -2.9895,
    "log_sess": 2.5105,
    "log_age": 3.5728,
    "nz": 11.9316,
    "inc7": 0.4346,
    "inc5": 0.4467,
    "inc14": 0.4095,
    "run": 0.7488,
    "spike": 33.2301,
    "sustain": 0.6505,
    "g37": 1.1107,
    "g77": 0.8127,
    "last3_over_need": 0.0999,
    "med5_over_need": 0.08,
    "cv7": 0.474,
    "last_over_med6": 53.2395,
    "log_geomean3": 4.5615,
    "slope_fav": -0.5342,
    "inc_med": 1.9574,
    "slope_sess": 0.4448,
    "young": 0.1652,
    "fav_young": -0.495,
    "sess_young": 0.4069,
    "log_proj_flat": -3.9169,
    "log_proj_g": -3.3928,
    "log_proj3_g": -2.7224,
    "log_projnz_g": -2.6698,
    "log_proj_decay": -3.6242,
    "log_nz_rate": 4.7644,
    "log_need": 11.447,
    "level_x_slope": 0.7794,
    "inc_x_level": 1.9574,
    "fav_x_level": -12.9922,
}

SD = {
    "log_last3": 1.5461,
    "log_med5": 1.8094,
    "log_last1": 1.571,
    "log_last7": 1.5022,
    "log_visits": 1.315,
    "slope7": 0.4147,
    "slope14": 0.2043,
    "slope3": 0.7339,
    "log_fav": 0.5263,
    "log_sess": 0.5864,
    "log_age": 1.5817,
    "nz": 4.0278,
    "inc7": 0.1897,
    "inc5": 0.2211,
    "inc14": 0.1732,
    "run": 1.102,
    "spike": 178.634,
    "sustain": 0.2382,
    "g37": 1.8216,
    "g77": 1.4171,
    "last3_over_need": 0.1673,
    "med5_over_need": 0.125,
    "cv7": 0.5281,
    "last_over_med6": 236.1885,
    "log_geomean3": 1.5563,
    "slope_fav": 1.2608,
    "inc_med": 1.2245,
    "slope_sess": 1.0661,
    "young": 0.3713,
    "fav_young": 1.1341,
    "sess_young": 0.9468,
    "log_proj_flat": 2.4114,
    "log_proj_g": 2.8509,
    "log_proj3_g": 2.2254,
    "log_projnz_g": 2.2241,
    "log_proj_decay": 2.6258,
    "log_nz_rate": 1.555,
    "log_need": 0.0715,
    "level_x_slope": 2.3104,
    "inc_x_level": 1.2245,
    "fav_x_level": 5.9157,
}


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _logslope(days):
    """Slope of log(daily + 1) against day index (per-day log growth)."""
    if len(days) < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in days]
    n = len(days)
    mx = (n - 1) / 2.0
    my = _mean(ys)
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def _incfrac(days):
    """Fraction of day-over-day increases (sustained growth vs one spike)."""
    if len(days) < 2:
        return 0.0
    up = sum(1 for i in range(1, len(days)) if days[i] > days[i - 1])
    return up / (len(days) - 1)


def game_features(g):
    """Feature vector for one game, in FEATURES order."""
    d = [max(0, int(x)) for x in g.get("daily_visits") or []]
    if not d:
        d = [0]
    v = max(0, int(g.get("visits") or 0))
    n = len(d)
    last1 = d[-1]
    last3 = _mean(d[-3:])
    last7 = _mean(d[-7:])
    first3 = _mean(d[:3])
    first7 = _mean(d[:7])
    med3 = _median(d[-3:])
    med5 = _median(d[-5:])
    med7 = _median(d[-7:])
    s7 = _logslope(d[-7:])
    s14 = _logslope(d)
    s3 = _logslope(d[-3:])
    run = 0
    for i in range(n - 1, 0, -1):
        if d[i] > d[i - 1]:
            run += 1
        else:
            break
    mx = max(d)
    nz = sum(1 for x in d if x > 0)
    fav = min(1.0, float(g.get("favorites") or 0) / max(1, v))
    sess = float(g.get("avg_session_min") or 0.0)
    age = max(1, int(g.get("days_since_release") or 1))
    need = max(1.0, 100000.0 - v)

    # Growth projection: recent level carried forward 30 days at the
    # recent log-slope (clamped), plus a damped variant. The ratio to the
    # visits still needed is the core breakout signal.
    nz_days = [x for x in d[-5:] if x > 0]
    nz_rate = _mean(nz_days) if nz_days else 0.0
    g_rate = max(-0.03, min(0.12, s7))
    if abs(g_rate) < 1e-6:
        mult = 30.0
    else:
        mult = ((1.0 + g_rate) ** 30 - 1.0) / g_rate
    proj = med5 * mult
    proj3 = last3 * mult
    projnz = nz_rate * mult
    gd = g_rate * 0.6
    multd = ((1.0 + gd) ** 30 - 1.0) / gd if abs(gd) > 1e-6 else 30.0
    projd = med5 * multd

    log_fav = math.log(fav + 0.005)
    log_sess = math.log(sess + 0.5)
    log_med5 = math.log(med5 + 1)
    young = 1.0 if age <= 7 else 0.0
    geomean3 = math.exp(_mean([math.log(x + 1.0) for x in d[-3:]])) - 1.0

    f = {
        "log_last3": math.log(last3 + 1),
        "log_med5": log_med5,
        "log_last1": math.log(last1 + 1),
        "log_last7": math.log(last7 + 1),
        "log_visits": math.log(v + 1),
        "slope7": s7,
        "slope14": s14,
        "slope3": s3,
        "log_fav": log_fav,
        "log_sess": log_sess,
        "log_age": math.log(age),
        "nz": float(nz),
        "inc7": _incfrac(d[-7:]),
        "inc5": _incfrac(d[-5:]),
        "inc14": _incfrac(d),
        "run": float(run),
        "spike": mx / max(1.0, med5 + 1),
        "sustain": min(d[-3:]) / max(1.0, float(max(d[-3:]))),
        "g37": math.log((last3 + 5) / (first3 + 5)),
        "g77": math.log((last7 + 5) / (first7 + 5)),
        "last3_over_need": last3 / max(1.0, need / 30.0),
        "med5_over_need": med5 / max(1.0, need / 30.0),
        "cv7": (math.sqrt(_mean([(x - last7) ** 2 for x in d[-7:]]))
                / max(1.0, last7)),
        "last_over_med6": last1 / max(1.0, _median(d[-7:-1]) if n > 1 else 1.0),
        "log_geomean3": math.log(geomean3 + 1),
        "slope_fav": s7 * log_fav,
        "inc_med": _incfrac(d[-7:]) * log_med5,
        "slope_sess": s7 * log_sess,
        "young": young,
        "fav_young": young * log_fav,
        "sess_young": young * log_sess,
        "log_proj_flat": math.log(max(1.0, med5 * 30.0) / need),
        "log_proj_g": math.log(max(1.0, proj) / need),
        "log_proj3_g": math.log(max(1.0, proj3) / need),
        "log_projnz_g": math.log(max(1.0, projnz) / need),
        "log_proj_decay": math.log(max(1.0, projd) / need),
        "log_nz_rate": math.log(nz_rate + 1),
        "log_need": math.log(need),
        "level_x_slope": log_med5 * s7,
        "inc_x_level": _incfrac(d[-7:]) * log_med5,
        "fav_x_level": log_fav * log_med5,
    }
    return [f[k] for k in FEATURES]


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_probability(feats, visits):
    """P(game passes 100,000 visits within 30 days).

    The regression predicts log future visits; the probability is the
    normal tail past log(visits still needed), with the residual spread.
    """
    pred = INTERCEPT
    for name, x in zip(FEATURES, feats):
        pred += COEF[name] * (x - MU[name]) / SD[name]
    need = max(1.0, 100000.0 - visits)
    return norm_cdf((pred - math.log(need)) / RESID_STD)


def week_drift(games):
    """Platform drift: total daily visits, last days vs first days.

    A viral week drifts up across the whole platform, a quiet week drifts
    down, and a week where nothing breaks out is flat and weak. Returns
    (drift3, drift7): the ratio of the mean of the last 3 (7) days' totals
    to the mean of the first 3 (7) days' totals, over every game.
    """
    if not games:
        return 1.0, 1.0
    ndays = max(len(g.get("daily_visits") or []) for g in games)
    ndays = max(ndays, 1)
    totals = [0.0] * ndays
    for g in games:
        d = g.get("daily_visits") or []
        for i, x in enumerate(d):
            totals[i] += max(0, int(x))
    k3 = min(3, ndays)
    k7 = min(7, ndays)
    first3 = _mean(totals[:k3])
    last3 = _mean(totals[-k3:])
    first7 = _mean(totals[:k7])
    last7 = _mean(totals[-k7:])
    drift3 = last3 / first3 if first3 > 0 else 1.0
    drift7 = last7 / first7 if first7 > 0 else 1.0
    return drift3, drift7


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    drift3, drift7 = week_drift(games)
    # A week where nothing breaks out is flat on both horizons: the only
    # answer that scores is the empty list (any pick scores 0 there).
    if drift3 < 1.10 and drift7 < 1.08:
        return []
    # Shortlist length follows the week kind the drift implies: quiet
    # weeks have only a couple of breakouts, so extra picks dilute the
    # score; viral weeks have more breakouts than the list can hold.
    if drift3 < 1.35:
        limit = 3
    elif drift3 < 1.60:
        limit = 6
    else:
        limit = 10
    scored = []
    for g in games:
        try:
            visits = int(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        feats = game_features(g)
        scored.append((breakout_probability(feats, visits), gid))
    # Highest probability first; id breaks ties so the output is stable.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:limit]]


def find_input(argv):
    """Locate the snapshot file: argv, then the input mount, then stdin.

    The harness mounts the case at /input (and names it in
    $MAKEFUN_INPUT_DIR, which is the mount's own path on every driver);
    the mount holds exactly one <id>.in file per run.
    """
    if len(argv) > 1:
        return argv[1], None
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if names:
        return os.path.join(in_dir, names[0]), names[0][:-3]
    return None, None


def main(argv):
    in_path, case_id = find_input(argv)
    try:
        if in_path is not None:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            if case_id is None:
                case_id = os.path.splitext(os.path.basename(in_path))[0]
                if case_id.endswith(".in"):
                    case_id = case_id[:-3]
        else:
            snapshot = json.load(sys.stdin)
            case_id = "stdin"
    except Exception:
        # A snapshot we cannot read still gets a valid (empty) answer.
        snapshot = {"games": []}
        case_id = case_id or "stdin"
    try:
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    out_path = None
    if len(argv) > 2:
        out_path = argv[2]
    else:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        out_path = os.path.join(out_dir, case_id + ".out")
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError:
        # Nowhere to write the file: fall back to stdout so the answer
        # is at least visible (the harness reads the file, not stdout).
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

