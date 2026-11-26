import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def parse(header, rows):
    cols = []
    for i, name in enumerate(header):
        if name.endswith("X"):
            continue
        numeric = name[:1].isupper()
        goal = name.endswith("+") or name.endswith("-")
        cols.append((i, name, numeric, goal))
    data = []
    for r in rows:
        d = {}
        for i, name, numeric, goal in cols:
            v = r[i].strip() if i < len(r) else "?"
            if v == "?" or v == "":
                d[i] = None
            elif numeric:
                try:
                    d[i] = float(v)
                except ValueError:
                    d[i] = None
            else:
                d[i] = v
        data.append(d)
    return cols, data


def badness(cols, data):
    goals = [(i, name.endswith("-")) for i, name, n, g in cols if g]
    norm = {}
    for i, minimise in goals:
        vals = [d[i] for d in data if d[i] is not None]
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        norm[i] = (lo, hi, minimise)
    scores = []
    for d in data:
        s, c = 0.0, 0
        for i, (lo, hi, mn) in norm.items():
            if d[i] is None:
                continue
            x = (d[i] - lo) / (hi - lo) if hi > lo else 0.0
            if not mn:
                x = 1 - x
            s += x
            c += 1
        scores.append(s / c if c else 0.0)
    return scores


def candidates(cols, data, bad):
    nb = sum(bad)
    ng = len(bad) - nb
    out = []
    for i, name, numeric, goal in cols:
        if goal or name == "DATA":
            continue
        idx = [k for k, d in enumerate(data) if d[i] is not None]
        if not idx:
            continue
        best = None
        if numeric:
            vals = sorted(set(data[k][i] for k in idx))
            if len(vals) > 20:
                sv = sorted(data[k][i] for k in idx)
                vals = sorted(set(sv[int(q * (len(sv) - 1) / 20)] for q in range(21)))
            for a in range(len(vals)):
                for b in range(a, len(vals)):
                    lo, hi = vals[a], vals[b]
                    bc = gc = 0
                    for k in idx:
                        if lo <= data[k][i] <= hi:
                            if bad[k]:
                                bc += 1
                            else:
                                gc += 1
                    if bc + gc == len(idx):
                        continue
                    sc = bc / nb - gc / ng - 0.001 * (b - a)
                    if best is None or sc > best[0]:
                        best = (sc, {"column": name, "lo": lo, "hi": hi}, bc, gc)
        else:
            for v in set(data[k][i] for k in idx):
                bc = sum(1 for k in idx if data[k][i] == v and bad[k])
                gc = sum(1 for k in idx if data[k][i] == v and not bad[k])
                sc = bc / nb - gc / ng
                if best is None or sc > best[0]:
                    best = (sc, {"column": name, "value": v}, bc, gc)
        if best and best[0] > 0:
            out.append(best)
    out.sort(key=lambda t: -t[0])
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cols, data = parse(header, rows)
    scores = badness(cols, data)
    order = sorted(scores)
    cut = order[int(len(order) * 0.75)] if order else 0
    bad = [s > cut for s in scores]
    if sum(bad) == 0 or sum(bad) == len(bad):
        bad = [s >= cut for s in scores]
    nb = sum(bad)
    print("Rows: %d, bad (worst quarter on combined normalised goals): %d" % (len(bad), nb))
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                k = int(a)
                print("Row %d: badness %.3f, %s" % (k, scores[k], "BAD" if bad[k] else "ok"))
            except (ValueError, IndexError):
                pass
    cands = candidates(cols, data, bad)[:6]
    print("Bad plans most commonly share:")
    factors = []
    for sc, f, bc, gc in cands:
        if "value" in f:
            desc = "%s = %s" % (f["column"], f["value"])
        else:
            desc = "%s in [%g, %g]" % (f["column"], f["lo"], f["hi"])
        print("  %s  (in %d/%d bad, %d other rows)" % (desc, bc, nb, gc))
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
