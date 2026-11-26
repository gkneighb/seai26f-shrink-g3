import json
import sys

from ask1 import load, score_rows, to_float
from ask5 import analyse
from ask2 import guess


def cell(data, n, c):
    r = data[n]
    return r[c].strip() if c < len(r) else "?"


def matches(f, raw):
    if "value" in f:
        return raw == f["value"]
    v = to_float(raw)
    return v is not None and f["lo"] <= v <= f["hi"]


def effective_scores(header, data, rows):
    gi, vals, scores = score_rows(header, data)
    out = {}
    missing = [n for n in rows if n not in scores]
    guesses = {}
    if missing:
        try:
            _, _, guesses = guess(sys.argv[1])
        except Exception:
            guesses = {}
    ks = range(len(gi))
    lo = [min(v[k] for v in vals.values()) for k in ks]
    hi = [max(v[k] for v in vals.values()) for k in ks]
    gv = {}
    for n in rows:
        if n in scores:
            out[n] = scores[n]
            gv[n] = vals[n]
        else:
            g = guesses.get(str(n))
            if g is None:
                out[n] = float("inf")
                gv[n] = [None] * len(gi)
                continue
            v = [g[header[i]] for i in gi]
            norm = [(min(max(v[k], lo[k]), hi[k]) - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
                    for k in ks]
            out[n] = (sum(x * x for x in norm) / len(norm)) ** 0.5
            gv[n] = v
    return gi, out, gv


def main():
    path = sys.argv[1]
    nums = [int(a) for a in sys.argv[2:4]]
    a, b = nums
    header, data = load(path)
    gi, sc, gv = effective_scores(header, data, [a, b])
    better_n, worse_n = (a, b) if sc[a] <= sc[b] else (b, a)
    better = "a" if better_n == a else "b"
    print(f"Plan A = row {a}, plan B = row {b}.")
    print(f"Combined distance to ideal (lower is better): A={sc[a]:.4f}, B={sc[b]:.4f}.")
    print(f"Plan {better.upper()} (row {better_n}) is the better plan.")

    reasons = []
    words = []
    for k, c in enumerate(gi):
        x, y = gv[better_n][k], gv[worse_n][k]
        if x is not None and y is not None and x < y:
            reasons.append(c)
            words.append(f"{header[c]} is lower in the better plan "
                         f"({cell(data, better_n, c)} vs {cell(data, worse_n, c)}).")
    try:
        _, _, top = analyse(path)
    except Exception:
        top = []
    for _, f, p, k in top:
        c = header.index(f["column"])
        rb, rw = cell(data, better_n, c), cell(data, worse_n, c)
        if matches(f, rw) and not matches(f, rb):
            reasons.append(c)
            words.append(f"{f['column']}: the weaker plan has {rw}, a setting where {p:.0%} of "
                         f"{k} similar historical plans were in the worst quarter; the better plan has {rb}.")
    print("Reasons:")
    for w in words:
        print("  - " + w)
    if not words:
        print("  - The better plan has the smaller overall distance to the ideal point.")
    out = []
    for c in reasons:
        ra, rb = cell(data, a, c), cell(data, b, c)
        out.append({"column": header[c], "a": ra, "b": rb})
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main()
