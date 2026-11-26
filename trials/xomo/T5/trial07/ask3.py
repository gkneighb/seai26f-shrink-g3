import sys, csv as _csv
from ezr import same


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        rd = _csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def compare(a, b):
    a, b = sorted(a), sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]
    sced = [num(r[si]) for r in rows]
    vals = sorted(v for v in sced if v is not None)
    med = vals[len(vals) // 2]
    hi, lo = [], []
    for r, s in zip(rows, sced):
        y = num(r[ri])
        if y is None or s is None:
            continue
        (hi if s > med else lo).append(y)
    named = compare(hi, lo)
    mean = lambda t: sum(t) / len(t) if t else float("nan")
    print("SCED median: %s" % med)
    print("Relaxed (SCED > median): n=%d mean risk=%.3f" % (len(hi), mean(hi)))
    print("Others: n=%d mean risk=%.3f" % (len(lo), mean(lo)))
    print("Relaxed vs other schedules: %s" % named)

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h, t = [], []
        for r in rows:
            y = num(r[ri])
            if y is None:
                continue
            c = r[ci].lower()
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)
        coin = compare(h, t)
        print("Coin check (heads vs tails): %s" % coin)
    import json
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
