import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def parse(header, rows):
    cols = {}
    for j, name in enumerate(header):
        if name.endswith("X"):
            continue
        numeric = name[0].isupper()
        vals = []
        for r in rows:
            v = r[j].strip() if j < len(r) else "?"
            if v == "?" or v == "":
                vals.append(None)
            elif numeric:
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(None)
            else:
                vals.append(v)
        cols[name] = (numeric, vals)
    return cols


def badness(cols, n):
    goals = [k for k in cols if k[-1] in "+-"]
    score = np.zeros(n)
    for g in goals:
        v = np.array([np.nan if x is None else x for x in cols[g][1]], float)
        if g.endswith("+"):
            v = -v
        v = np.where(np.isnan(v), np.nanmedian(v), v)
        rk = v.argsort().argsort() / max(n - 1, 1)
        score += rk
    return score / max(len(goals), 1), goals


def candidates(name, numeric, vals):
    present = [v for v in vals if v is not None]
    out = []
    if not present:
        return out
    if numeric:
        u = sorted(set(present))
        if len(u) > 20:
            u = sorted(set(np.quantile(present, np.linspace(0, 1, 21))))
        for i in range(len(u)):
            for j in range(i, len(u)):
                out.append((u[i], u[j]))
    else:
        for v in sorted(set(present)):
            out.append(v)
    return out


def matches(numeric, vals, c):
    if numeric:
        return np.array([v is not None and c[0] <= v <= c[1] for v in vals])
    return np.array([v == c for v in vals])


def main():
    header, rows = load(sys.argv[1])
    n = len(rows)
    cols = parse(header, rows)
    score, goals = badness(cols, n)
    bad = score >= np.quantile(score, 0.75)
    print(f"{n} rows; goals: {', '.join(goals)}; bad = worst quarter on combined goal rank "
          f"({int(bad.sum())} rows)")
    feats = {k: v for k, v in cols.items() if k not in goals}
    if "DATA" in feats and len(set(feats["DATA"][1])) == n:
        del feats["DATA"]
    cur = np.ones(n, bool)
    chosen = []
    used = set()
    total_bad = bad.sum()
    prec = bad[cur].mean() if n else 0
    for _ in range(6):
        best = None
        for name, (numeric, vals) in feats.items():
            if name in used:
                continue
            for c in candidates(name, numeric, vals):
                m = matches(numeric, vals, c) & cur
                k = m.sum()
                if k < max(5, 0.03 * n):
                    continue
                nb = bad[m].sum()
                p = nb / k
                s = p * nb / total_bad
                if best is None or s > best[0]:
                    best = (s, name, c, m, p, numeric)
        if best is None or best[4] < prec + 0.02:
            break
        s, name, c, m, p, numeric = best
        used.add(name)
        cur = m
        prec = p
        if numeric:
            f = {"column": name, "lo": c[0], "hi": c[1]}
            print(f"{name} in [{c[0]}, {c[1]}] -> {p:.0%} bad ({int(m.sum())} rows)")
        else:
            f = {"column": name, "value": c}
            print(f"{name} = {c} -> {p:.0%} bad ({int(m.sum())} rows)")
        chosen.append(f)
    print("RESULT " + json.dumps({"factors": chosen}))


if __name__ == "__main__":
    main()
