import sys
import json

from ask1 import load, score_rows, goal_indices, to_num
from ask2 import feature_indices, build_ranges


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs)
    sy = sum((y - my) ** 2 for y in ys)
    if sx <= 0 or sy <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) ** 0.5


def compare(path, a, b):
    header, data = load(path)
    scored, gi = score_rows(header, data, list(range(len(data))))
    dist = {r: d for d, r in scored}
    if a not in dist or b not in dist:
        sc, _ = score_rows(header, data, [a, b])
        dist = {r: d for d, r in sc}
    da, db = dist.get(a, float("inf")), dist.get(b, float("inf"))
    better = "a" if da <= db else "b"
    w, l = (a, b) if better == "a" else (b, a)
    print(f"Plan A = row {a}, plan B = row {b}.")
    print(f"Combined distance to ideal (lower is better): A={da:.4f}, B={db:.4f}.")
    print(f"Plan {better.upper()} is the better plan.")

    reasons = []
    for i in gi:
        xw, xl = to_num(data[w][i]), to_num(data[l][i])
        if xw is not None and xl is not None and xw < xl:
            print(f"- {header[i]} is lower in plan {better.upper()} ({data[w][i]} vs {data[l][i]}).")
            reasons.append({"column": header[i], "a": data[a][i], "b": data[b][i]})

    feats = feature_indices(header)
    ranges = build_ranges(header, data, feats)
    rows = list(dist.keys())
    cand = []
    for i in feats:
        vw, vl = data[w][i], data[l][i]
        if vw == vl or vw == "?" or vl == "?":
            continue
        name = header[i]
        if name[0].isupper():
            pts = [(to_num(data[r][i]), dist[r]) for r in rows if i < len(data[r])]
            pts = [(x, d) for x, d in pts if x is not None]
            xw, xl = to_num(vw), to_num(vl)
            if xw is None or xl is None or i not in ranges:
                continue
            c = corr([p[0] for p in pts], [p[1] for p in pts])
            lo, hi = ranges[i]
            span = hi - lo if hi > lo else 1.0
            eff = c * (xw - xl) / span
            if eff < 0:
                cand.append((-eff, i, "lower" if xw < xl else "higher"))
        else:
            def md(v):
                ds = [dist[r] for r in rows if i < len(data[r]) and data[r][i] == v]
                return sum(ds) / len(ds) if ds else None
            mw, ml = md(vw), md(vl)
            if mw is not None and ml is not None and mw < ml:
                cand.append((ml - mw, i, "different"))
    cand.sort(reverse=True)
    for eff, i, how in cand[:5]:
        name = header[i]
        if how == "different":
            print(f"- {name} is {data[w][i]} in plan {better.upper()} versus {data[l][i]}; plans with {data[w][i]} tend to score closer to ideal.")
        else:
            print(f"- {name} is {how} in plan {better.upper()} ({data[w][i]} vs {data[l][i]}); across the data this tends to go with better plans.")
        reasons.append({"column": name, "a": data[a][i], "b": data[b][i]})

    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    a, b = int(sys.argv[2]), int(sys.argv[3])
    compare(sys.argv[1], a, b)


if __name__ == "__main__":
    main()
