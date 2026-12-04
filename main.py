#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout (make.fun).

Reads one snapshot JSON from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Pure standard library, deterministic, no network.

Method: a gradient-boosted-tree ensemble (3 seeds x 100 depth-3 trees,
fitted offline on the 12 public practice snapshots) scores every eligible
game's probability of passing 100,000 visits within 30 days. The score
uses the game's growth shape (log-linear slope + R^2 smoothness over its
14 daily counts, separately over its non-zero days for new launches),
its level against the headroom to 100k, its favorites share and session
length (staying power), its age, and week-level platform drift
(including how many smooth steady growers the snapshot holds). Games
scoring at or above the threshold are listed, likeliest first, at most
10. A week with no smooth grower and a flat-or-falling established
platform is treated as a no-breakout week and answered with an empty
list, unless some game scores very highly.
"""
import json
import math
import os
import statistics
import sys

os.umask(0o022)

BASE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- features
def _slope_log(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(max(v, 1.0)) for v in vals]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _r2_log(vals):
    n = len(vals)
    if n < 3:
        return 0.0
    xs = list(range(n))
    ys = [math.log(max(v, 1.0)) for v in vals]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ss_tot = sum((y - my) ** 2 for y in ys)
    if ss_tot <= 0:
        return 0.0
    ss_res = sum((y - (my + s * (x - mx))) ** 2 for x, y in zip(xs, ys))
    return 1.0 - ss_res / ss_tot


def _week_stats(games):
    elig = [g for g in games if g["visits"] < 25000]

    def ratio(sub):
        if not sub:
            return 1.0
        a = 0
        b = 0
        for g in sub:
            d = g["daily_visits"]
            h = len(d) // 2
            a += sum(d[:h])
            b += sum(d[h:])
        return b / max(a, 1)

    old = [g for g in games if g["days_since_release"] >= 60]
    big = [g for g in games if g["visits"] >= 25000]
    growers = 0
    s14s = []
    n_full = 0
    for g in elig:
        nz = [v for v in g["daily_visits"] if v > 0]
        if len(nz) == 14:
            n_full += 1
            s = _slope_log(g["daily_visits"])
            s14s.append(s)
            if 0.10 <= s < 0.25 and _r2_log(g["daily_visits"]) > 0.8:
                growers += 1
    ndays = len(games[0]["daily_visits"]) if games else 14
    half = ndays // 2
    tot = [sum(g["daily_visits"][t] for g in games) for t in range(ndays)]
    return {
        "w_n_growers": float(growers),
        "w_plat_old": ratio(old),
        "w_plat_big": ratio(big),
        "w_plat_all": sum(tot[7:]) / max(sum(tot[:7]), 1),
        "w_med_s14": statistics.median(s14s) if s14s else 0.0,
        "w_n_newlaunch": float(
            sum(1 for g in elig if g["days_since_release"] <= 5)
        ),
        "_n_full": n_full,
    }


def game_features(g, plat_ratio, week):
    d = g["daily_visits"]
    n = len(d)
    last = d[-1]
    m3 = sum(d[-3:]) / 3.0
    m7 = sum(d[-7:]) / 7.0
    m14 = sum(d) / n
    head = 100000 - g["visits"]
    fav = g["favorites"] / max(g["visits"], 1)
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    nz = [v for v in d if v > 0]
    nnz = len(nz)
    s_nz = _slope_log(nz)
    if nnz >= 2:
        g_nz = (math.log(max(last, 1)) - math.log(max(nz[0], 1))) / max(nnz - 1, 1)
    else:
        g_nz = 0.0
    s7 = _slope_log(d[-7:])
    s14 = _slope_log(d)
    mx = max(d)
    med = statistics.median(d) or 1
    since_max = (n - 1) - d.index(mx)
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else m7
    zeros = sum(1 for v in d if v == 0)
    ups = [b > a for a, b in zip(d[-7:-1], d[-6:])]
    up = sum(ups) / len(ups) if ups else 0.5
    ratios = [math.log(max(b, 1) / max(a, 1)) for a, b in zip(d[-7:-1], d[-6:])]
    r_sd = statistics.pstdev(ratios) if len(ratios) > 1 else 0.0
    f = {
        "log_last": math.log1p(last),
        "log_m7": math.log1p(m7),
        "log_m3": math.log1p(m3),
        "log_visits": math.log1p(g["visits"]),
        "log_head": math.log1p(head),
        "cover": last * 30.0 / max(head, 1),
        "log_cover": math.log(last * 30.0 / max(head, 1) + 1e-9),
        "s_nz": s_nz,
        "g_nz": g_nz,
        "s7": s7,
        "s14": s14,
        "nnz": float(nnz),
        "fav": fav,
        "sess": sess,
        "fav_x_snz": fav * s_nz,
        "sess_x_snz": sess * s_nz,
        "fav_x_gnz": fav * g_nz,
        "sess_x_gnz": sess * g_nz,
        "log_age": math.log(max(age, 1)),
        "is_new": 1.0 if age < 14 else 0.0,
        "zeros": float(zeros),
        "last_over_max": last / max(mx, 1.0),
        "since_max": float(since_max),
        "m3_over_m7": m3 / max(m7, 1.0),
        "last_over_m7": last / max(m7, 1.0),
        "up_frac": up,
        "r_sd": r_sd,
        "plat_ratio": plat_ratio,
        "log_plat": math.log(plat_ratio),
        "m3_over_prev3": m3 / max(prev3, 1.0),
        "spike": mx / max(med, 1.0),
        "r2_14": _r2_log(d),
        "r2_7": _r2_log(d[-7:]),
        "r2_nz": _r2_log(nz),
        "s7c": max(-0.1, min(0.4, s7)),
        "s14c": max(-0.1, min(0.4, s14)),
        "snz_c": max(-0.1, min(0.8, s_nz)),
        "age": float(age),
        "log_fav": math.log(fav + 0.005),
        "last_over_first7": last / max(sum(d[:7]) / 7.0, 1.0),
    }
    f.update(week)
    return f


# ------------------------------------------------------------------- model
def _bin_value(x, edges):
    # edges: ascending unique quantile cut points; bin index in [0, len-2]
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    b = lo - 1
    if b < 0:
        return 0
    if b > len(edges) - 2:
        return len(edges) - 2
    return b


def _tree_value(tree, xb):
    # tree: [value] for a leaf, or [feat, bin, left, right]
    while len(tree) > 1:
        tree = tree[2] if xb[tree[0]] <= tree[1] else tree[3]
    return tree[0]


def load_model():
    with open(os.path.join(BASE, "model.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def predict(model, feats_list):
    edges = model["edges"]
    names = model["features"]
    out = []
    for f in feats_list:
        xb = [_bin_value(f[name], edges[i]) for i, name in enumerate(names)]
        ps = []
        for m in model["models"]:
            total = m["init"]
            for tree in m["trees"]:
                total += m["lr"] * _tree_value(tree, xb)
            if total > 30:
                total = 30.0
            elif total < -30:
                total = -30.0
            ps.append(1.0 / (1.0 + math.exp(-total)))
        out.append(sum(ps) / len(ps))
    return out


# --------------------------------------------------------------------- main
def run(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    ndays = len(games[0]["daily_visits"]) if games else 14
    half = ndays // 2
    tot = [sum(g["daily_visits"][t] for g in games) for t in range(ndays)]
    plat = sum(tot[half:]) / max(sum(tot[:half]), 1)
    week = _week_stats(games)
    n_full = week.pop("_n_full")
    model = load_model()
    elig = [g for g in games if g["visits"] < 25000]
    feats = [game_features(g, plat, week) for g in elig]
    probs = predict(model, feats)
    ranked = sorted(
        ((p, g["id"]) for p, g in zip(probs, elig)),
        key=lambda t: (-t[0], t[1]),
    )
    threshold = model["threshold"]
    picks = [gid for p, gid in ranked[:10] if p >= threshold]
    dw = model["dead_week"]
    if (
        n_full >= dw["min_full_history"]
        and week["w_n_growers"] == 0
        and week["w_plat_old"] < dw["max_plat_old"]
        and (not ranked or ranked[0][0] < dw["min_p"])
    ):
        picks = []
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")))
    os.chmod(output_path, 0o644)


def main(argv):
    if len(argv) >= 3:
        input_path, output_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = sorted(
            fn for fn in os.listdir(in_dir) if fn.endswith(".in")
        )
        if not names:
            return 2
        case_id = names[0][:-3]
        input_path = os.path.join(in_dir, names[0])
        output_path = os.path.join("/output", case_id + ".out")
    try:
        run(input_path, output_path)
    except Exception as exc:  # never crash a case: an empty list is valid
        sys.stderr.write("radar error: %r\n" % (exc,))
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as fh:
                fh.write('{"ranked":[]}')
            os.chmod(output_path, 0o644)
        except Exception:
            pass
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
