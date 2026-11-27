import csv
import json
import sys
import statistics


def is_num(name):
    return name[:1].isupper()


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def analyse(path, ia, ib, top=5):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    ra, rb = rows[ia], rows[ib]

    def score(r):
        s = 0.0
        for i in goals:
            v = to_float(r[i])
            if v is None:
                continue
            s += v if header[i].endswith("+") else -v
        return s

    sa, sb = score(ra), score(rb)
    better = "a" if sa >= sb else "b"

    cands = []
    for i, h in enumerate(header):
        if i in goals or i in ignore or not is_num(h):
            continue
        va, vb = to_float(ra[i]), to_float(rb[i])
        if va is None or vb is None or va == vb:
            continue
        col = [to_float(r[i]) for r in rows if i < len(r)]
        col = [c for c in col if c is not None]
        sd = statistics.pstdev(col) if len(col) > 1 else 0
        if sd == 0:
            sd = 1.0
        cands.append((abs(va - vb) / sd, h, ra[i], rb[i]))
    cands.sort(key=lambda t: -t[0])
    reasons = [{"column": h, "a": a, "b": b} for _, h, a, b in cands[:top]]

    print("Row a (%d): goals %s" % (ia, {header[i]: ra[i] for i in goals}))
    print("Row b (%d): goals %s" % (ib, {header[i]: rb[i] for i in goals}))
    print("Row %s is flagged more strongly as smelly (goal score a=%g, b=%g)."
          % (better, sa, sb))
    print("Metrics that differ most between the two methods (what the author can act on):")
    for _, h, a, b in cands[:top]:
        print("  %s: a=%s, b=%s" % (h, a, b))
    return {"better": better, "reasons": reasons}


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    res = analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
