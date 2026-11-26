import sys
import json
from ask1 import load, score_rows, goal_indices
from ask2 import feature_indices, is_num_col, tofloat


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def compare(header, rows, a, b):
    gi, vals, scores = score_rows(header, rows)
    sa = scores.get(a)
    sb = scores.get(b)
    if sa is None and sb is None:
        better = "a"
    elif sa is None:
        better = "b"
    elif sb is None:
        better = "a"
    else:
        better = "a" if sa <= sb else "b"
    win, lose = (a, b) if better == "a" else (b, a)
    reasons = []

    # goals where the winner is better
    for i in gi:
        x, y = tofloat(rows[win][i]), tofloat(rows[lose][i])
        if x is None or y is None or x == y:
            continue
        good = x > y if header[i].endswith("+") else x < y
        if good:
            reasons.append((10.0 + abs(x - y), i, "goal"))
    goal_part = sorted(reasons, key=lambda z: -z[0])
    feats = []
    sc_idx = list(scores)
    sv = [scores[n] for n in sc_idx]
    ssd = (sum((s - sum(sv) / len(sv)) ** 2 for s in sv) / len(sv)) ** 0.5 if sv else 1.0
    ssd = ssd or 1.0
    for i in feature_indices(header):
        name = header[i]
        if i >= len(rows[win]) or i >= len(rows[lose]):
            continue
        xw, xl = rows[win][i], rows[lose][i]
        if xw in ("?", "") or xl in ("?", "") or xw == xl:
            continue
        if is_num_col(name):
            fw, fl = tofloat(xw), tofloat(xl)
            if fw is None or fl is None or fw == fl:
                continue
            pts = [(tofloat(rows[n][i]), scores[n]) for n in sc_idx
                   if i < len(rows[n]) and tofloat(rows[n][i]) is not None]
            if not pts:
                continue
            xs = [p[0] for p in pts]
            c = pearson(xs, [p[1] for p in pts])
            span = (max(xs) - min(xs)) or 1.0
            favorable = (fw < fl) if c > 0 else (fw > fl)
            if favorable and c != 0:
                feats.append((abs(c) * abs(fw - fl) / span, i))
        else:
            def mean(v):
                s = [scores[n] for n in sc_idx if i < len(rows[n]) and rows[n][i] == v]
                return sum(s) / len(s) if s else None
            mw, ml = mean(xw), mean(xl)
            if mw is None or ml is None:
                continue
            if mw < ml:
                feats.append(((ml - mw) / ssd, i))
    feats.sort(key=lambda z: -z[0])
    chosen = [i for _, i in feats[:5]]
    goal_cols = [i for _, i, _ in goal_part]
    return better, scores, goal_cols, chosen


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, scores, goal_cols, feat_cols = compare(header, rows, a, b)
    name = {"a": a, "b": b}[better]
    other = b if better == "a" else a
    print("Plan %s (row %d) is preferred over plan %s (row %d)." %
          (better.upper(), name, "B" if better == "a" else "A", other))
    if name in scores and other in scores:
        print("Distance from ideal across effort, months, defects, risk (lower is better): "
              "row %d = %.4f, row %d = %.4f" % (a, scores.get(a, float('nan')), b, scores.get(b, float('nan'))))
    out = []
    for i in goal_cols:
        print("- Outcome %s: row %d has %s versus %s for row %d, which is better."
              % (header[i], name, rows[name][i], rows[other][i], other))
        out.append(i)
    for i in feat_cols:
        print("- Input %s: row %d has %s versus %s for row %d; across the data, this setting goes with better overall scores."
              % (header[i], name, rows[name][i], rows[other][i], other))
        out.append(i)
    reasons = [{"column": header[i], "a": rows[a][i], "b": rows[b][i]} for i in out]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
