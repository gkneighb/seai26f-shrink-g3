import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def analyse(path, subset=None):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    n = len(rows)
    cand = list(range(n)) if not subset else [i for i in subset if 0 <= i < n]
    vals = {}
    for g in goals:
        col = [num(rows[i][g]) if g < len(rows[i]) else None for i in range(n)]
        vals[g] = col
    norm = {}
    for g in goals:
        present = [vals[g][i] for i in range(n) if vals[g][i] is not None]
        lo, hi = min(present), max(present)
        span = (hi - lo) or 1.0
        maximise = header[g].endswith("+")
        norm[g] = []
        for i in range(n):
            v = vals[g][i]
            if v is None:
                norm[g].append(1.0)
                continue
            x = (v - lo) / span
            norm[g].append(1 - x if maximise else x)
    scores = []
    for i in cand:
        s = (sum(norm[g][i] ** 2 for g in goals) / len(goals)) ** 0.5
        scores.append((s, i))
    scores.sort()
    top = [i for _, i in scores[:5]]
    print("Plans that look unusually good on effort, months, defects and risk together")
    print("(ranked by closeness to the ideal of all four goals minimal, normalised):")
    for s, i in scores[:5]:
        print("row %d score %.3f " % (i, s) + " ".join(
            "%s=%s" % (header[g], rows[i][g]) for g in goals))
    return top


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.append(int(p))
                except ValueError:
                    pass
    top = analyse(path, subset)
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
