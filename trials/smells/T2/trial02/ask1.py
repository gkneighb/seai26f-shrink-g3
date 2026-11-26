import csv
import json
import sys


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def analyse(path, subset=None):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    proxy_names = ["LOC_method", "CYCLO_method", "ATFD_method", "FANOUT_method",
                   "MAXNESTING_method", "NOLV_method", "CFNAMM_method", "FDP_method",
                   "LAA_method", "CINT_method"]
    proxies = [header.index(n) for n in proxy_names if n in header and header.index(n) not in ignore]
    maxv = {}
    for i in proxies:
        vals = [num(r[i]) for r in rows if i < len(r) and num(r[i]) is not None]
        maxv[i] = max(vals) if vals and max(vals) > 0 else 1.0
    idxs = range(len(rows)) if not subset else [s for s in subset if 0 <= s < len(rows)]
    scored = []
    for n in idxs:
        r = rows[n]
        g = 0.0
        for i in goals:
            v = num(r[i]) if i < len(r) else None
            if v:
                g += v
        p = 0.0
        for i in proxies:
            v = num(r[i]) if i < len(r) else None
            if v is not None:
                p += v / maxv[i]
        p /= max(len(proxies), 1)
        scored.append((g * 1000 + p, n, g, p))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return header, scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for part in a.replace(",", " ").split():
                try:
                    subset.append(int(part))
                except ValueError:
                    pass
    header, scored = analyse(sys.argv[1], subset)
    top = scored[:5]
    print("Smelliest methods (rows numbered from 0): ranked by number of smells "
          "(Is_LM+, Is_FE+), then by size/complexity/coupling metrics.")
    for s, n, g, p in top:
        print(f"row {n}: smells={int(g)} complexity_score={p:.3f}")
    print("RESULT " + json.dumps({"best": [n for _, n, _, _ in top]}))


if __name__ == "__main__":
    main()
