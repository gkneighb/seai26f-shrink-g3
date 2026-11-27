import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def parse(header, rows):
    cols = []
    for i, name in enumerate(header):
        numeric = name[:1].isupper()
        ignore = name.endswith("X")
        goal = name.endswith("+") or name.endswith("-")
        cols.append((i, name, numeric, ignore, goal))
    data = []
    for r in rows:
        rec = []
        for i, name, numeric, ig, g in cols:
            v = r[i].strip() if i < len(r) else "?"
            if v == "?" or v == "":
                rec.append(None)
            elif numeric:
                try:
                    rec.append(float(v))
                except ValueError:
                    rec.append(None)
            else:
                rec.append(v)
        data.append(rec)
    return cols, data


def badness(cols, data):
    n = len(data)
    total = [0.0] * n
    cnt = [0] * n
    for i, name, numeric, ig, g in cols:
        if not g or not numeric:
            continue
        vals = [(d[i], k) for k, d in enumerate(data) if d[i] is not None]
        vals.sort()
        lo, hi = (vals[0][0], vals[-1][0]) if vals else (0, 1)
        if hi == lo:
            continue
        for v, k in vals:
            s = (v - lo) / (hi - lo)
            if name.endswith("+"):
                s = 1 - s
            total[k] += s
            cnt[k] += 1
    return [total[k] / cnt[k] if cnt[k] else 0.0 for k in range(n)]


def score(b, r, B, R):
    if b == 0:
        return 0.0
    pb = b / B
    pr = r / R if R else 0
    return pb * pb / (pb + pr)


def candidates(values):
    ds = sorted(set(values))
    if len(ds) > 12:
        step = (len(ds) - 1) / 11.0
        ds = sorted(set(ds[int(round(k * step))] for k in range(12)))
    return ds


def find_factors(cols, data, bad):
    n = len(data)
    B = sum(bad)
    R = n - B
    found = []
    for i, name, numeric, ig, g in cols:
        if g or ig or name == "DATA":
            continue
        idx = [k for k in range(n) if data[k][i] is not None]
        if not idx:
            continue
        best = None
        if numeric:
            ds = candidates([data[k][i] for k in idx])
            for a in range(len(ds)):
                for z in range(a, len(ds)):
                    if a == 0 and z == len(ds) - 1:
                        continue
                    lo, hi = ds[a], ds[z]
                    b = r = 0
                    for k in idx:
                        if lo <= data[k][i] <= hi:
                            if bad[k]:
                                b += 1
                            else:
                                r += 1
                    s = score(b, r, B, R)
                    lift = (b / B) / max(r / R, 1e-9) if B and R else 0
                    if (b + r) and b / (b + r) > B / n and (best is None or s > best[0]):
                        best = (s, {"column": name, "lo": lo, "hi": hi}, b, r)
        else:
            for v in set(data[k][i] for k in idx):
                b = sum(1 for k in idx if data[k][i] == v and bad[k])
                r = sum(1 for k in idx if data[k][i] == v and not bad[k])
                s = score(b, r, B, R)
                if (b + r) and b / (b + r) > B / n and (best is None or s > best[0]):
                    best = (s, {"column": name, "value": v}, b, r)
        if best:
            found.append(best)
    found.sort(key=lambda x: -x[0])
    return found[:6]


def main():
    header, rows = load(sys.argv[1])
    cols, data = parse(header, rows)
    sc = badness(cols, data)
    n = len(sc)
    order = sorted(range(n), key=lambda k: -sc[k])
    nb = max(1, n // 4)
    badset = set(order[:nb])
    bad = [k in badset for k in range(n)]
    found = find_factors(cols, data, bad)
    print("Rows: %d; 'bad' = worst quarter (%d rows) by mean normalised "
          "EFFORT-, MONTHS-, DEFECTS-, RISKS- (all minimised)." % (n, nb))
    print("Settings most common among the bad plans (vs the rest):")
    out = []
    for s, f, b, r in found:
        if "value" in f:
            desc = "%s = %s" % (f["column"], f["value"])
        else:
            desc = "%s in [%g, %g]" % (f["column"], f["lo"], f["hi"])
        print("  %s: %d of %d bad plans, %d of %d others" % (desc, b, nb, r, n - nb))
        out.append(f)
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
