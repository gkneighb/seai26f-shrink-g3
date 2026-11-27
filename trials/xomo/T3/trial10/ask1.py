import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    allowed = None
    if len(sys.argv) > 2:
        allowed = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    allowed.add(int(p))
                except ValueError:
                    pass
    vals = {}
    for gi in goals:
        col = [to_num(r[gi]) for r in rows if gi < len(r)]
        col = [c for c in col if c is not None]
        vals[gi] = (min(col), max(col)) if col else (0, 1)
    scores = []
    for idx, r in enumerate(rows):
        if allowed is not None and idx not in allowed:
            continue
        tot = 0.0
        n = 0
        ok = True
        for gi in goals:
            v = to_num(r[gi]) if gi < len(r) else None
            if v is None:
                ok = False
                break
            lo, hi = vals[gi]
            x = (v - lo) / (hi - lo) if hi > lo else 0.0
            if header[gi].endswith("+"):
                x = 1 - x
            tot += x * x
            n += 1
        if ok and n:
            scores.append((math.sqrt(tot / n), idx))
    scores.sort()
    best = [i for _, i in scores[:5]]
    print("Plans closest to the ideal (lowest effort, months, defects, risk together), best first:")
    for s, i in scores[:5]:
        detail = ", ".join(f"{header[g]}={rows[i][g]}" for g in goals)
        print(f"row {i}: distance-to-ideal={s:.4f}; {detail}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
