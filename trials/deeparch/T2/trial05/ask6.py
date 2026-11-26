import sys
import json
from ask1 import load, to_num
from ask2 import predict
from ask5 import analyse as factor_analyse

GOAL = "Aws-theano-"


def matches(factor, raw):
    s = raw.strip() if raw is not None else "?"
    if s in ("?", ""):
        return False
    if "value" in factor:
        x = to_num(s)
        v = factor["value"]
        if x is not None and isinstance(v, (int, float)):
            return x == float(v)
        return s == str(v)
    x = to_num(s)
    if x is None:
        return False
    return factor["lo"] <= x <= factor["hi"]


def compare(path, a, b):
    header, rows = load(path)
    gi = header.index(GOAL)
    guesses = None
    bills = {}
    for idx in (a, b):
        r = rows[idx]
        v = to_num(r[gi]) if gi < len(r) else None
        if v is None:
            if guesses is None:
                guesses = predict(path)
            v = guesses[str(idx)][GOAL]
            print("Row %d has no bill yet; estimated %.4f from similar runs" % (idx, v))
        bills[idx] = v
    if bills[a] <= bills[b]:
        better, worse, bl, wl = a, b, "a", "b"
    else:
        better, worse, bl, wl = b, a, "b", "a"
    print("Row %d bill %.4f vs row %d bill %.4f -> launch row %d (%s), saving %.4f"
          % (a, bills[a], b, bills[b], better, bl, abs(bills[a] - bills[b])))

    factors = factor_analyse(path)
    ra, rb = rows[a], rows[b]
    reasons = []
    used = set()
    for f in factors:
        col = f["column"]
        j = header.index(col)
        rw = rows[worse][j] if j < len(rows[worse]) else "?"
        rbt = rows[better][j] if j < len(rows[better]) else "?"
        if matches(f, rw) and not matches(f, rbt) and col not in used:
            used.add(col)
            reasons.append(col)
    if not reasons:
        diffs = []
        for j, name in enumerate(header):
            if j == gi:
                continue
            va = ra[j].strip() if j < len(ra) else "?"
            vb = rb[j].strip() if j < len(rb) else "?"
            if va == vb:
                continue
            xa, xb = to_num(va), to_num(vb)
            col_vals = [to_num(r[j]) for r in rows if j < len(r)]
            col_vals = [x for x in col_vals if x is not None]
            if xa is not None and xb is not None and col_vals:
                rng = (max(col_vals) - min(col_vals)) or 1.0
                diffs.append((abs(xa - xb) / rng, name))
            else:
                diffs.append((0.5, name))
        diffs.sort(key=lambda t: -t[0])
        reasons = [n for _, n in diffs[:3]]
    out = []
    for col in reasons:
        j = header.index(col)
        va = ra[j] if j < len(ra) else "?"
        vb = rb[j] if j < len(rb) else "?"
        out.append({"column": col, "a": va, "b": vb})
        print(" %s: row a=%s, row b=%s" % (col, va, vb))
    return {"better": bl, "reasons": out}


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    res = compare(sys.argv[1], a, b)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
