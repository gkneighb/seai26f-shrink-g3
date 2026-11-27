import csv
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def roles(header):
    info = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        info.append({
            "i": i, "name": h,
            "num": h[0].isupper(),
            "goal": h.endswith("+") or h.endswith("-"),
            "w": 1 if h.endswith("+") else (-1 if h.endswith("-") else 0),
        })
    return info


def num(v):
    try:
        return float(v)
    except ValueError:
        return None


def ranges(info, data):
    rg = {}
    for c in info:
        if not c["num"]:
            continue
        vals = [num(r[c["i"]]) for r in data if c["i"] < len(r)]
        vals = [v for v in vals if v is not None]
        if vals:
            rg[c["i"]] = (min(vals), max(vals))
    return rg


def norm(v, lo_hi):
    lo, hi = lo_hi
    return 0.0 if hi == lo else (v - lo) / (hi - lo)


def loss(xs, ys, ws):
    n = len(xs)
    if n == 0:
        return 0.0
    return sum(math.exp(w * (x - y) / n) for x, y, w in zip(xs, ys, ws)) / n


def compare(info, data, rg, ra, rb):
    xs, ys, ws, names = [], [], [], []
    for c in info:
        if not c["goal"] or c["i"] not in rg:
            continue
        x, y = num(ra[c["i"]]), num(rb[c["i"]])
        if x is None or y is None:
            continue
        xs.append(norm(x, rg[c["i"]]))
        ys.append(norm(y, rg[c["i"]]))
        ws.append(c["w"])
        names.append(c["name"])
    # continuous domination: a better if moving b->a loses less
    la = loss(xs, ys, ws)  # loss of going from a to b
    lb = loss(ys, xs, ws)
    return ("a" if la > lb else "b"), xs, ys, ws, names


def main():
    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    header, data = load(path)
    info = roles(header)
    rg = ranges(info, data)
    ra, rb = data[ia], data[ib]
    better, xs, ys, ws, names = compare(info, data, rg, ra, rb)
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    wl = "a" if better == "a" else "b"

    reasons = []
    lines = []
    # goal reasons: goals where winner is better
    for c in info:
        if not c["goal"] or c["i"] not in rg:
            continue
        x, y = num(ra[c["i"]]), num(rb[c["i"]])
        if x is None or y is None or x == y:
            continue
        a_good = (x > y) if c["w"] > 0 else (x < y)
        if a_good == (better == "a"):
            reasons.append({"column": c["name"], "a": ra[c["i"]], "b": rb[c["i"]]})
            lines.append("- %s is %s for plan %s (%s) than plan %s (%s)." % (
                c["name"], "better", better, win[c["i"]],
                "b" if better == "a" else "a", lose[c["i"]]))
    # largest differences among non-goal inputs
    diffs = []
    for c in info:
        if c["goal"] or c["i"] not in rg:
            continue
        x, y = num(ra[c["i"]]), num(rb[c["i"]])
        if x is None or y is None or x == y:
            continue
        d = abs(norm(x, rg[c["i"]]) - norm(y, rg[c["i"]]))
        diffs.append((d, c))
    diffs.sort(key=lambda t: -t[0])
    inputs = []
    for d, c in diffs[:3]:
        reasons.append({"column": c["name"], "a": ra[c["i"]], "b": rb[c["i"]]})
        inputs.append("%s (a=%s, b=%s)" % (c["name"], ra[c["i"]], rb[c["i"]]))

    print("Plan %s (row %d) is preferred over plan %s (row %d)." % (
        better, ia if better == "a" else ib, "b" if better == "a" else "a",
        ib if better == "a" else ia))
    print("Reasons (goals are minimised, so lower is better):")
    for l in lines:
        print(l)
    if inputs:
        print("Largest differences in project inputs: " + "; ".join(inputs) + ".")
    print("RESULT " + __import__("json").dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
