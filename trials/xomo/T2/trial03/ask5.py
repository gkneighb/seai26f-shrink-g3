import sys
import json

from ask1 import load, goal_columns, score_rows
from ask2 import feature_columns, parse_features


def candidates(vals):
    d = sorted(set(vals))
    if len(d) > 12:
        c = sorted({d[int(round(i * (len(d) - 1) / 10))] for i in range(11)})
    else:
        c = d
    return c


def analyse(header, rows, frac=0.25):
    goals = goal_columns(header)
    feats = feature_columns(header, goals)
    parsed = parse_features(rows, feats)
    scored = score_rows(header, rows)
    if len(scored) < 4:
        return [], 0
    nbad = max(1, int(len(scored) * frac))
    bad = {n for _, n in scored[-nbad:]}
    rest = {n for _, n in scored[:-nbad]}
    B, R = len(bad), len(rest)
    found = []
    for j, (ci, numeric) in enumerate(feats):
        name = header[ci]
        best = None

        def evaluate(test, spec):
            nonlocal best
            b = sum(1 for n in bad if parsed[n][j] is not None and test(parsed[n][j]))
            r = sum(1 for n in rest if parsed[n][j] is not None and test(parsed[n][j]))
            if b == 0:
                return
            pb, pr = b / B, (r / R if R else 0.0)
            if pb <= pr:
                return
            s = pb * pb / (pb + pr)
            if best is None or s > best[0]:
                best = (s, spec, pb, pr)

        if numeric:
            vals = [p[j] for p in parsed if p[j] is not None]
            if not vals:
                continue
            c = candidates(vals)
            for a in range(len(c)):
                for z in range(a, len(c)):
                    lo, hi = c[a], c[z]
                    if a == 0 and z == len(c) - 1:
                        continue
                    evaluate(lambda x, lo=lo, hi=hi: lo <= x <= hi,
                             {"column": name, "lo": lo, "hi": hi})
        else:
            for v in sorted({p[j] for p in parsed if p[j] is not None}):
                evaluate(lambda x, v=v: x == v, {"column": name, "value": v})
        if best:
            found.append(best)
    found.sort(key=lambda t: -t[0])
    return found[:6], nbad


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    top, nbad = analyse(header, rows)
    print(f"Bad plans = the worst quarter ({nbad} plans) by distance from the "
          "ideal on effort, months, defects and risks. Settings most "
          "over-represented among them compared with the other plans:")
    factors = []
    for s, spec, pb, pr in top:
        if "value" in spec:
            desc = f"{spec['column']} = {spec['value']}"
        else:
            desc = f"{spec['column']} in {spec['lo']} .. {spec['hi']}"
        print(f"{desc}: in {pb:.0%} of bad plans vs {pr:.0%} of the others")
        factors.append(spec)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
