import sys
import json
import ezr


def load(path):
    return list(ezr.csv(path))


def guess(header, rows, k=7, cap=1500):
    t = ezr.Tbl([header] + rows)
    ys = t.cols.y
    unknown = [i for i, r in enumerate(rows)
               if all(r[c.at] == "?" for c in ys)]
    known = [r for r in rows
             if all(r[c.at] != "?" for c in ys)]
    if len(known) > cap:
        known = ezr.some(known, cap)
    out = {}
    for i in unknown:
        r = rows[i]
        if not known:
            out[str(i)] = {c.name: 0 for c in ys}
            continue
        near = sorted(known, key=lambda z: t.distx(r, z))[:k]
        g = {}
        for c in ys:
            vals = [float(z[c.at]) for z in near]
            m = sum(vals) / len(vals)
            g[c.name] = 1 if m >= 0.5 else 0
        out[str(i)] = g
    return out


def main(path, picks=None):
    data = load(path)
    header, rows = data[0], data[1:]
    guesses = guess(header, rows)
    for i, g in guesses.items():
        lm = g.get("Is_LM+")
        fe = g.get("Is_FE+")
        if lm and fe:
            verdict = "long method AND feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print("row %s: %s" % (i, verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
