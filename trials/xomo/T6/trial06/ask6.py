import sys, json
from ezr import Tbl, csv, Num


def d2h(tbl, row):
    ds = [abs(y.norm(row[y.at]) - y.heaven) for y in tbl.cols.y if row[y.at] != "?"]
    if not ds:
        return None
    return (sum(d * d for d in ds) / len(ds)) ** 0.5


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / (sxx * syy) ** 0.5


def main(path, picks=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    a, b = int(picks[0]), int(picks[1])
    ra, rb = rows[a], rows[b]
    da, db = d2h(tbl, ra), d2h(tbl, rb)
    if da is None or db is None:
        better = "a" if db is None and da is not None else "b"
        if da is None and db is None:
            better = "a"
    else:
        better = "a" if da <= db else "b"
    rw, rl = (ra, rb) if better == "a" else (rb, ra)
    wn, ln = (a, b) if better == "a" else (b, a)

    reasons = []
    lines = []
    # goal columns: where the winner is better
    for y in tbl.cols.y:
        vw, vl = rw[y.at], rl[y.at]
        if vw == "?" or vl == "?" or vw == vl:
            continue
        good = (vw < vl) if y.heaven == 0 else (vw > vl)
        if good:
            reasons.append({"column": y.name, "a": ra[y.at], "b": rb[y.at]})
            lines.append("%s is %s in row %d versus %s in row %d (%s is better)"
                         % (y.name, vw, wn, vl, ln, "lower" if y.heaven == 0 else "higher"))

    # input columns that plausibly drive the difference
    scored = []
    ys = [(r, d2h(tbl, r)) for r in rows]
    ys = [(r, d) for r, d in ys if d is not None]
    for c in tbl.cols.x:
        if not isinstance(c, Num):
            continue
        vw, vl = rw[c.at], rl[c.at]
        if vw == "?" or vl == "?" or vw == vl:
            continue
        pts = [(r[c.at], d) for r, d in ys if r[c.at] != "?"]
        k = corr([p[0] for p in pts], [p[1] for p in pts])
        effect = -k * (c.norm(vw) - c.norm(vl))  # positive: winner's value lowers distance
        if effect > 0:
            scored.append((effect, c, vw, vl, k))
    scored.sort(key=lambda t: -t[0])
    for effect, c, vw, vl, k in scored[:3]:
        reasons.append({"column": c.name, "a": ra[c.at], "b": rb[c.at]})
        lines.append("%s: %s in row %d versus %s in row %d; across all plans, %s values tend to go with %s results"
                     % (c.name, vw, wn, vl, ln, "higher" if k > 0 else "lower",
                        "worse" if k > 0 else "better") if False else
                     "%s: %s in row %d versus %s in row %d; across all plans, %s values go with better overall scores"
                     % (c.name, vw, wn, vl, ln, "lower" if k > 0 else "higher"))

    print("Plan %s (row %d) is preferred over plan %s (row %d)."
          % (better.upper(), wn, "B" if better == "a" else "A", ln))
    if da is not None and db is not None:
        print("Combined distance to heaven over all goals (0 is best): row %d = %.3f, row %d = %.3f"
              % (a, da, b, db))
    print("Reasons:")
    for l in lines:
        print(" - " + l)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
