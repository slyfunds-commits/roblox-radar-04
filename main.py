"""Roblox Radar: despiked trend + regime list.

Reads one snapshot (/input/<id>.in or $MAKEFUN_INPUT_DIR), ranks the
eligible games (visits < 25,000) likeliest to pass 100,000 visits within
30 days, writes {"ranked": [...]} to /output/<id>.out.

Model: per game, despike the daily series (cap at 3x the median of its
positive days), compute 21 features, score with two OLS models fitted on
the 12 practice snapshots (weights.json), rank-average the two models,
then cut the list by the week kind read off the established games.
Stdlib only. Deterministic: sorted iteration, no randomness, no time,
no network.
"""

import json
import math
import os

ELIGIBLE_MAX = 25000


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return float(xs[m])
    return 0.5 * (float(xs[m - 1]) + float(xs[m]))


def _linfit(xs, ys):
    """Least-squares y ~ a + b*x. Returns (slope, r2)."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0.0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    sst = sum((y - my) ** 2 for y in ys)
    if sst == 0.0:
        return b, 0.0
    ssr = sum((y - (my + b * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ssr / sst
    return b, r2 if r2 > 0.0 else 0.0


def despike(days):
    """Cap each day at 3x the median of the positive days."""
    pos = [v for v in days if v > 0]
    if not pos:
        return list(days)
    cap = 3.0 * _median(pos)
    return [v if v <= cap else cap for v in days]


def _first3_nonzero(d):
    nz = [v for v in d if v > 0]
    if not nz:
        return 0.0
    head = nz[:3]
    return sum(head) / len(head)


def _growth(recent, base):
    """log(recent/base) with the base floored at 10% of the recent level,
    so a launch from zero claims at most ~10x."""
    if recent <= 0:
        return 0.0
    den = base if base > 0.1 * recent else 0.1 * recent
    return math.log(recent / den)


def _ratio_last3_first3(d):
    """Week-kind ratio: last-3 mean over the positional first-3 mean
    (first 3 days, zeros included), denominator floored at 10% of the
    recent level."""
    if not d:
        return 1.0
    last3 = d[-3:]
    last3mean = sum(last3) / len(last3)
    if last3mean <= 0:
        return 1.0
    first3 = d[:3]
    first3mean = sum(first3) / len(first3) if first3 else 0.0
    den = first3mean if first3mean > 0.1 * last3mean else 0.1 * last3mean
    return last3mean / den


def week_medians(games):
    """Platform drift from established games (visits >= 25k) and all games:
    median(last-3 mean / first-3 mean)."""
    est = []
    allr = []
    for g in games:
        d = despike([float(v) for v in g.get("daily_visits", [])])
        r = _ratio_last3_first3(d)
        allr.append(r)
        if float(g.get("visits", 0) or 0) >= ELIGIBLE_MAX:
            est.append(r)
    med_est = _median(est) if est else 1.0
    med_all = _median(allr) if allr else 1.0
    return med_est, med_all


def list_len(med_est, med_all):
    if med_est < 0.85:
        return 0
    if med_est > 1.15:
        return 10
    if med_all > 1.05:
        return 6
    return 2


def game_features(g, med_est, med_all):
    days = [float(v) for v in g.get("daily_visits", [])]
    d = despike(days)
    n = len(d)
    visits = float(g.get("visits", 0) or 0)
    fav = float(g.get("favorites", 0) or 0)
    sess = float(g.get("avg_session_min", 0) or 0)
    age = float(g.get("days_since_release", 1) or 1)
    # L3: the most recent day's despiked visits.
    last = d[-1] if n else 0.0
    nz = [v for v in d if v > 0]
    first3 = _first3_nonzero(d)

    last7 = d[-7:]
    first7 = d[:7]
    last7mean = sum(last7) / len(last7) if last7 else 0.0
    first7mean = sum(first7) / len(first7) if first7 else 0.0

    def slope_r2(window):
        pts = [(i, math.log(v)) for i, v in enumerate(window) if v > 0]
        if len(pts) < 2:
            return 0.0, 0.0
        return _linfit([p[0] for p in pts], [p[1] for p in pts])

    s7, r7 = slope_r2(last7)
    s14, r14 = slope_r2(d)

    mono = 0
    for a, b in zip(last7, last7[1:]):
        if b > a:
            mono += 1
    mono = mono / 6.0

    nzfrac = len(nz) / 14.0

    pos_raw = [v for v in days if v > 0]
    med_pos = _median(pos_raw) if pos_raw else 0.0
    peak = max(days) if days else 0.0
    spike_ratio = (peak / med_pos) if med_pos > 0 else 1.0

    floor_ratio = 1.0
    if d:
        pk = max(d)
        pi = d.index(pk)
        if pi < n - 1:
            pre = [v for v in d[:pi] if v > 0]
            post = d[pi + 1:]
            if pre and post:
                base = sum(pre) / len(pre)
                if base > 0:
                    floor_ratio = (sum(post) / len(post)) / base

    total = sum(d)
    spike_share = (max(d) / total) if total > 0 else 0.0

    g7 = _growth(last7mean, first7mean)

    sc = min(0.25, max(-0.05, s7))
    proj_total = 0.0
    for t in range(1, 31):
        proj_total += last * math.exp(sc * t) * (0.9 ** t)
    proj = math.log(proj_total + 1.0)

    return [
        math.log(last + 1.0),
        math.log(visits + 1.0),
        math.log(first3 + 1.0),
        _growth(last, first3),
        s7,
        r7,
        s14,
        r14,
        mono,
        (fav / visits * 10.0) if visits > 0 else 0.0,
        sess / 10.0,
        math.log(age) if age > 0 else 0.0,
        nzfrac,
        math.log(spike_ratio) if spike_ratio > 0 else 0.0,
        med_est,
        med_all,
        g7,
        floor_ratio,
        spike_share,
        g7 - (math.log(med_est) if med_est > 0 else 0.0),
        proj,
    ]


def predict(weights, feats):
    def ols(model):
        mu = model["mean"]
        sd = model["std"]
        w = model["coef"]
        cols = model["cols"]
        total = model["intercept"]
        for i, c in enumerate(cols):
            s = sd[i]
            z = (feats[c] - mu[i]) / s if s > 0 else 0.0
            total += w[i] * z
        return total

    return ols(weights["v1"]), ols(weights["v2"])


def rank_games(games, weights):
    med_est, med_all = week_medians(games)
    elig = [g for g in games if float(g.get("visits", 0) or 0) < ELIGIBLE_MAX]
    scored = []
    for g in elig:
        feats = game_features(g, med_est, med_all)
        s1, s2 = predict(weights, feats)
        scored.append((str(g["id"]), s1, s2))
    r1 = {t[0]: i + 1 for i, t in enumerate(sorted(scored, key=lambda t: (-t[1], t[0])))}
    r2 = {t[0]: i + 1 for i, t in enumerate(sorted(scored, key=lambda t: (-t[2], t[0])))}
    ordered = sorted(scored, key=lambda t: ((r1[t[0]] + r2[t[0]]) / 2.0, r1[t[0]], t[0]))
    k = list_len(med_est, med_all)
    return [t[0] for t in ordered[:k]], med_est, med_all


def main():
    bot_dir = os.environ.get("MAKEFUN_BOT_DIR") or os.path.dirname(os.path.abspath(__file__))
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isfile(in_dir):
        in_path = in_dir
    else:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            raise SystemExit("no .in file in input dir")
        in_path = os.path.join(in_dir, names[0])
    with open(in_path, encoding="utf-8") as f:
        snap = json.load(f)
    games = snap.get("games", [])
    with open(os.path.join(bot_dir, "weights.json"), encoding="utf-8") as f:
        weights = json.load(f)
    ranked, _, _ = rank_games(games, weights)
    stem = os.path.splitext(os.path.basename(in_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
