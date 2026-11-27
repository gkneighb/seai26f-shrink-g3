import sys
import json
from ask1 import load, goal_indices, to_num
from ask2 import input_columns, column_kinds, predict
from ask5 import analyse, describe


def goal_vector(header, data, gi, r, train, kinds):
    row = data[r]
    v = [to_num(row[i]) if i < len(row) else None for i in gi]
    if all(x is not None for x in v):
        return v, False
    p = predict(header, data, r, train, kinds, gi)
    return [p[header[g]] for g in gi], True


def matches(f, header, row):
    i = header.index(f["column"])
    if i >= len(row) or row[i] in ("?", ""):
        return False
    if header[i][0].isupper():
        x = to_num(row[i])
        if x is None:
            return False
        if "value" in f:
            return x == f["value"]
        return f["lo"] <= x <= f["hi"]
    return row[i] == f["value"]


def compare(header, data, a, b):
    gi = goal_indices(header)
    cols = input_columns(header)
    kinds = column_kinds(header, data, cols)
    complete = {}
    for r, row in enumerate(data):
        v = [to_num(row[i]) if i < len(row) else None for i in gi]
        if all(x is not None for x in v):
            complete[r] = v
    train = list(complete)
    va, pa = goal_vector(header, data, gi, a, train, kinds)
    vb, pb = goal_vector(header, data, gi, b, train, kinds)
    pool = list(complete.values()) + [va, vb]
    lo = [min(v[k] for v in pool) for k in range(len(gi))]
    hi = [max(v[k] for v in pool) for k in range(len(gi))]

    def score(v):
        d = 0.0
        for k, g in enumerate(gi):
            span = hi[k] - lo[k]
            n = (v[k] - lo[k]) / span if span else 0.0
            if header[g].endswith("+"):
                n = 1 - n
            d += n * n
        return (d / len(gi)) ** 0.5

    sa, sb = score(va), score(vb)
    better = "a" if sa <= sb else "b"
    win, lose = (a, b) if better == "a" else (b, a)
    vw, vl = (va, vb) if better == "a" else (vb, va)

    reasons = []
    lines = []
    for k, g in enumerate(gi):
        name = header[g]
        better_here = vw[k] < vl[k] if name.endswith("-") else vw[k] > vl[k]
        if better_here:
            reasons.append({"column": name,
                            "a": data[a][g] if data[a][g] not in ("?", "") else str(round((va)[k], 4)),
                            "b": data[b][g] if data[b][g] not in ("?", "") else str(round((vb)[k], 4))})
            lines.append("%s is better in plan %s (%s vs %s)" %
                         (name, better, data[win][g], data[lose][g]))
    try:
        _, _, factors = analyse(header, data)
    except Exception:
        factors = []
    seen = set(r["column"] for r in reasons)
    for gain, f, pbad, pgood in factors:
        if f["column"] in seen:
            continue
        i = header.index(f["column"])
        if matches(f, header, data[lose]) and not matches(f, header, data[win]):
            reasons.append({"column": f["column"], "a": data[a][i], "b": data[b][i]})
            seen.add(f["column"])
            lines.append("%s: plan %s has %s, a setting typical of bad plans "
                         "(%s in %.0f%% of bad plans vs %.0f%% of others)" %
                         (f["column"], "b" if better == "a" else "a", data[lose][i],
                          describe(f), 100 * pbad, 100 * pgood))
    return better, sa, sb, pa or pb, reasons, lines


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    header, data = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, sa, sb, predicted, reasons, lines = compare(header, data, a, b)
    print("Plan A = row %d, plan B = row %d" % (a, b))
    print("Distance from ideal on effort, months, defects, risk (lower is better): "
          "A=%.4f, B=%.4f%s" % (sa, sb, " (some goals estimated from similar plans)" if predicted else ""))
    print("Plan %s is the better plan. Reasons:" % better.upper())
    for l in lines:
        print("  - " + l)
    if not lines:
        print("  - no single goal clearly favours it; it is closer to ideal overall")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
