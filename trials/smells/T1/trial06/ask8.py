import sys, csv, json, heapq


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def main(path, idx):
    header, raw = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    inputs = [i for i, h in enumerate(header)
              if i not in goals and not h.endswith("X") and h[:1].isupper()]
    cols = {}
    for c in inputs:
        vals = []
        for r in raw:
            try:
                vals.append(float(r[c]))
            except (ValueError, IndexError):
                vals.append(None)
        good = sorted(v for v in vals if v is not None)
        med = good[len(good) // 2] if good else 0.0
        cols[c] = [med if v is None else v for v in vals]
    lm = header.index("Is_LM+")
    fe = header.index("Is_FE+")

    def flag(r):
        try:
            return float(r[lm]) == 1 or float(r[fe]) == 1
        except ValueError:
            return False

    flags = [flag(r) for r in raw]
    n = len(raw)
    if idx < 0 or idx >= n:
        print("Row out of range")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    if not flags[idx]:
        print("Row %d is not flagged; no change needed." % idx)
        print("RESULT " + json.dumps({"changes": {}}))
        return

    rng = {}
    for c in inputs:
        lo, hi = min(cols[c]), max(cols[c])
        rng[c] = (hi - lo) or 1.0
    others = [i for i in range(n) if i != idx]
    cur = {c: cols[c][idx] for c in inputs}
    dist = {i: sum(abs(cols[c][i] - cur[c]) / rng[c] for c in inputs) for i in others}

    K = 7

    def score(d):
        near = heapq.nsmallest(K, others, key=lambda i: d[i])
        return sum(1.0 / (0.05 + d[i]) for i in near if flags[i]) / \
            sum(1.0 / (0.05 + d[i]) for i in near)

    # candidate values from unflagged rows
    cands = {}
    for c in inputs:
        u = sorted(set(cols[c][i] for i in others if not flags[i]))
        if len(u) > 12:
            u = [u[int(k * (len(u) - 1) / 11)] for k in range(12)]
        cands[c] = u

    changes = {}
    s = score(dist)
    for _ in range(8):
        if s == 0:
            break
        best = None
        for c in inputs:
            old = cur[c]
            r = rng[c]
            for v in cands[c]:
                if v == old:
                    continue
                d = {}
                for i in others:
                    x = cols[c][i]
                    d[i] = dist[i] - abs(x - old) / r + abs(x - v) / r
                sc = score(d)
                cost = abs(v - cols[c][idx]) / r
                key = (sc, cost)
                if best is None or key < best[0]:
                    best = (key, c, v, d)
        if best is None or best[0][0] >= s:
            break
        (s, _c), c, v, d = best
        cur[c] = v
        dist = d
        changes[c] = v

    out = {}
    for c, v in changes.items():
        if v != cols[c][idx]:
            out[header[c]] = int(v) if float(v).is_integer() else v
    print("Row %d is flagged (LM+ or FE+)." % idx)
    if out:
        print("Suggested smallest change (based on similar un-flagged methods):")
        for k, v in out.items():
            print("  %s: %s -> %s" % (k, raw[idx][header.index(k)], v))
        print("Remaining flagged-neighbour score after change: %.3f" % s)
    else:
        print("No change found that moves this method toward un-flagged neighbours.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    p = sys.argv[1]
    r = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    main(p, r)
