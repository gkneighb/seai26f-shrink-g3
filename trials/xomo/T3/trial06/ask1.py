import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(x):
    try:
        return float(x)
    except Exception:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-") and h[:1].isupper()]
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        try:
            sel = [int(a) for a in sys.argv[2:]]
            sel = [s for s in sel if 0 <= s < len(rows)]
            if sel:
                cand = sel
        except ValueError:
            pass
    vals = {}
    for r in cand:
        v = [num(rows[r][g]) if g < len(rows[r]) else None for g in goals]
        if all(x is not None for x in v):
            vals[r] = v
    ids = list(vals)
    lo = [min(vals[r][k] for r in ids) for k in range(len(goals))]
    hi = [max(vals[r][k] for r in ids) for k in range(len(goals))]
    score = {}
    for r in ids:
        s = 0
        for k in range(len(goals)):
            d = hi[k] - lo[k]
            n = (vals[r][k] - lo[k]) / d if d else 0
            s += n * n
        score[r] = math.sqrt(s / len(goals))
    ranked = sorted(ids, key=lambda r: score[r])
    top = ranked[:5]
    print("Best plans (closest to ideal on effort, months, defects, risk together; 0 = ideal):")
    for r in top:
        desc = ", ".join(f"{header[g]}={vals[r][k]:g}" for k, g in enumerate(goals))
        print(f"row {r}: score={score[r]:.4f}; {desc}")
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
