import sys
import json
import math

from ask1 import load, score_rows, goal_columns, to_num
from ask2 import feature_columns, is_numeric, cell


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def analyse(path, a, b):
    header, data = load(path)
    allrows = list(range(len(data)))
    gcols, scores = score_rows(header, data, allrows)
    sa, sb = scores[a], scores[b]
    win, lose = (a, b) if sa <= sb else (b, a)
    better = "a" if win == a else "b"

    reasons = []  # (strength, column, text)
    # goals
    for g in gcols:
        vw, vl = to_num(cell(data[win], g)), to_num(cell(data[lose], g))
        if vw is not None and vl is not None and vw < vl:
            reasons.append((10 + (vl - vw) / (abs(vl) + 1e-9), header[g],
                            f"{header[g]} is lower ({cell(data[win], g)} vs {cell(data[lose], g)})"))
    goal_reasons = list(reasons)

    feats = [i for i in feature_columns(header) if header[i] != "DATA"]
    scored = [r for r in allrows if any(to_num(cell(data[r], g)) is not None for g in gcols)]
    feat_reasons = []
    for i in feats:
        xw, xl = cell(data[win], i), cell(data[lose], i)
        if xw == xl or xw in ("?", "") or xl in ("?", ""):
            continue
        if is_numeric(header[i]):
            fw, fl = to_num(xw), to_num(xl)
            if fw is None or fl is None:
                continue
            xs, ys = [], []
            for r in scored:
                v = to_num(cell(data[r], i))
                if v is not None:
                    xs.append(v)
                    ys.append(scores[r])
            if not xs:
                continue
            rng = max(xs) - min(xs)
            if rng <= 0:
                continue
            c = pearson(xs, ys)
            gain = -c * (fw - fl) / rng  # positive if winner's value is favourable
            if gain > 0:
                word = "lower" if fw < fl else "higher"
                feat_reasons.append((gain, header[i],
                                     f"{header[i]} is {word} ({xw} vs {xl}), which goes with better plans in this data"))
        else:
            sums = {}
            for r in scored:
                v = cell(data[r], i)
                sums.setdefault(v, []).append(scores[r])
            if xw in sums and xl in sums:
                mw = sum(sums[xw]) / len(sums[xw])
                ml = sum(sums[xl]) / len(sums[xl])
                if mw < ml:
                    feat_reasons.append((ml - mw, header[i],
                                         f"{header[i]} = {xw} (vs {xl}) is typically associated with better plans"))
    feat_reasons.sort(key=lambda t: -t[0])
    chosen = goal_reasons + feat_reasons[:3]
    return header, data, better, win, lose, sa, sb, chosen


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    try:
        a, b = int(sys.argv[2]), int(sys.argv[3])
    except ValueError:
        print("row numbers must be integers")
        return
    header, data, better, win, lose, sa, sb, chosen = analyse(sys.argv[1], a, b)
    name = {"a": "plan A", "b": "plan B"}
    print(f"Plan A (row {a}) distance from ideal: {sa:.3f}; plan B (row {b}) distance from ideal: {sb:.3f} (lower is better).")
    print(f"Recommendation: {name[better]} is the better plan (row {win}).")
    print("Reasons:")
    out = []
    for _, col, text in chosen:
        print("  - " + text)
        ci = header.index(col)
        out.append({"column": col, "a": cell(data[a], ci), "b": cell(data[b], ci)})
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main()
