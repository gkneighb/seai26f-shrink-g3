import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def parse_roles(header):
    roles = []
    for h in header:
        name = h.strip()
        if name.endswith("X"):
            roles.append("ignore")
        elif name.endswith("-") or name.endswith("+"):
            roles.append("goal")
        else:
            roles.append("num" if name[:1].isupper() else "sym")
    return roles


def mean_var(xs):
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    return m, v


def analyse(header, rows, focus):
    roles = parse_roles(header)
    gi = next(i for i, r in enumerate(roles) if r == "goal")
    data = []
    for idx, row in enumerate(rows):
        try:
            y = float(row[gi])
        except (ValueError, IndexError):
            continue
        data.append((idx, row, y))
    if not data:
        print("No usable rows.")
        return []
    ys = [d[2] for d in data]
    gm, gv = mean_var(ys)
    print(f"{len(data)} runs, goal '{header[gi]}': mean {gm:.4g}, min {min(ys):.4g}, max {max(ys):.4g}")
    srt = sorted(ys)
    q3 = srt[int(0.75 * (len(srt) - 1))]
    print(f"Expensive = top quartile (>= {q3:.4g}).")
    cands = []
    for ci, role in enumerate(roles):
        if role != "sym":
            continue
        groups = {}
        for idx, row, y in data:
            if ci >= len(row):
                continue
            v = row[ci].strip()
            if v == "?" or v == "":
                continue
            groups.setdefault(v, []).append(y)
        best = None
        for v, g in groups.items():
            rest = [y for idx, row, y in data
                    if ci < len(row) and row[ci].strip() != v and row[ci].strip() not in ("?", "")]
            if len(g) < 3 or len(rest) < 3:
                continue
            m1, v1 = mean_var(g)
            m2, v2 = mean_var(rest)
            se = math.sqrt(v1 / len(g) + v2 / len(rest)) or 1e-12
            t = (m1 - m2) / se
            hi_share = sum(1 for y in g if y >= q3) / len(g)
            if t > 0 and (best is None or t > best[0]):
                best = (t, header[ci], v, len(g), m1, m2, hi_share)
        if best:
            cands.append(best)
    cands.sort(reverse=True)
    out = []
    print("\nSettings most associated with high cost:")
    for t, col, v, n, m1, m2, hs in cands[:6]:
        print(f"  {col} = {v}: {n} runs, mean cost {m1:.4g} vs {m2:.4g} otherwise, "
              f"{hs*100:.0f}% of them expensive (t={t:.1f})")
        if t >= 2:
            out.append({"column": col, "value": v})
    if not out and cands:
        t, col, v = cands[0][0], cands[0][1], cands[0][2]
        out.append({"column": col, "value": v})
    if focus:
        print("\nRequested rows:")
        for i in focus:
            if 0 <= i < len(rows):
                print(f"  row {i}: " + ", ".join(f"{h}={x}" for h, x in zip(header, rows[i])))
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [rows]")
        return
    header, rows = load(sys.argv[1])
    focus = []
    for a in sys.argv[2:]:
        try:
            focus.append(int(a))
        except ValueError:
            pass
    factors = analyse(header, rows, focus)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
