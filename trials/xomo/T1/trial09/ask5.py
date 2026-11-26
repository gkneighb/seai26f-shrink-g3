import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def is_num(name):
    return name[0].isupper()


def parse(header, rows):
    cols = {}
    goals = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
            continue
        if h == "DATA":
            continue
        cols[i] = h
    data = []
    for r in rows:
        d = []
        for i, h in enumerate(header):
            v = r[i].strip() if i < len(r) else "?"
            if v == "?" or v == "":
                d.append(None)
            elif is_num(h):
                try:
                    d.append(float(v))
                except ValueError:
                    d.append(None)
            else:
                d.append(v)
        data.append(d)
    return cols, goals, data


def bad_rows(header, goals, data):
    n = len(data)
    score = [0.0] * n
    for g in goals:
        vals = [r[g] for r in data if r[g] is not None]
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        sign = 1 if header[g].endswith("-") else -1
        for k, r in enumerate(data):
            if r[g] is None:
                continue
            x = (r[g] - lo) / span
            score[k] += x if sign == 1 else 1 - x
    order = sorted(range(n), key=lambda k: -score[k])
    cut = max(1, n // 4)
    return set(order[:cut]), score


def fscore(inb, tot, B, N):
    if tot == 0 or inb == 0:
        return 0.0
    p = inb / tot
    if p <= B / N:
        return 0.0
    r = inb / B
    return 2 * p * r / (p + r)


def candidates(header, cols, data, bad):
    N = len(data)
    B = len(bad)
    out = []
    for i, h in cols.items():
        idx = [k for k in range(N) if data[k][i] is not None]
        if not idx:
            continue
        if is_num(h):
            vs = sorted(set(data[k][i] for k in idx))
            if len(vs) > 12:
                allv = sorted(data[k][i] for k in idx)
                vs = sorted(set(allv[int(q * (len(allv) - 1) / 12)] for q in range(13)))
            for a in range(len(vs)):
                for b in range(a, len(vs)):
                    lo, hi = vs[a], vs[b]
                    if a == 0 and b == len(vs) - 1:
                        continue
                    tot = inb = 0
                    for k in idx:
                        if lo <= data[k][i] <= hi:
                            tot += 1
                            if k in bad:
                                inb += 1
                    s = fscore(inb, tot, B, N)
                    if s > 0:
                        out.append((s, h, {"column": h, "lo": lo, "hi": hi}, inb, tot))
        else:
            for v in set(data[k][i] for k in idx):
                tot = sum(1 for k in idx if data[k][i] == v)
                inb = sum(1 for k in idx if data[k][i] == v and k in bad)
                s = fscore(inb, tot, B, N)
                if s > 0:
                    out.append((s, h, {"column": h, "value": v}, inb, tot))
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cols, goals, data = parse(header, rows)
    bad, _ = bad_rows(header, goals, data)
    if len(sys.argv) > 2:
        sel = set()
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                try:
                    k = int(t)
                    if 0 <= k < len(data):
                        sel.add(k)
                except ValueError:
                    pass
        if sel:
            bad = sel
    N = len(data)
    print("Rows: %d, bad rows (worst on combined effort/months/defects/risk): %d" % (N, len(bad)))
    cands = sorted(candidates(header, cols, data, bad), key=lambda c: -c[0])
    chosen = []
    used = set()
    for s, h, f, inb, tot in cands:
        if h in used:
            continue
        used.add(h)
        chosen.append(f)
        if "value" in f:
            d = "%s = %s" % (h, f["value"])
        else:
            d = "%s in %g..%g" % (h, f["lo"], f["hi"])
        print("Common in bad plans: %s (%d of %d rows with this are bad; %d of %d bad rows)"
              % (d, inb, tot, inb, len(bad)))
        if len(chosen) == 6:
            break
    print("RESULT " + json.dumps({"factors": chosen}))


if __name__ == "__main__":
    main()
