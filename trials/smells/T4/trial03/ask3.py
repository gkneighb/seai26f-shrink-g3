import sys
import json

from ask1 import load, to_float


def perm_p(a, b, n_perm=5000, seed=0):
    import numpy as np
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0
    allv = np.concatenate([a, b])
    na = len(a)
    obs = abs(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(allv)
        if abs(p[:na].mean() - p[na:].mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def compare(labels, G, goal_names, title, la, lb):
    """labels: list of group label (a, b or None) per row; G: rows x goals (nan = missing)."""
    import numpy as np
    alpha = 0.05 / max(1, len(goal_names))
    different = False
    print(f"{title}: {la} vs {lb}")
    for j, name in enumerate(goal_names):
        va = [G[i][j] for i, l in enumerate(labels) if l == la and not np.isnan(G[i][j])]
        vb = [G[i][j] for i, l in enumerate(labels) if l == lb and not np.isnan(G[i][j])]
        if not va or not vb:
            print(f"  {name}: not enough data")
            continue
        p = perm_p(va, vb)
        print(f"  {name}: rate {la}={np.mean(va):.3f} (n={len(va)}), "
              f"{lb}={np.mean(vb):.3f} (n={len(vb)}), p={p:.4f}")
        if p < alpha:
            different = True
    print(f"  -> {'DIFFERENT' if different else 'SAME'}")
    return "DIFFERENT" if different else "SAME"


def analyse(path):
    import numpy as np
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    names = [header[g] for g in goals]

    def cell(r, i):
        return r[i] if i < len(r) else "?"

    G = [[to_float(cell(r, g)) if str(cell(r, g)).strip() != "?" else float("nan")
          for g in goals] for r in rows]

    loc_i = header.index("LOC_method")
    labels = []
    for r in rows:
        v = to_float(cell(r, loc_i))
        if np.isnan(v):
            labels.append(None)
        else:
            labels.append("LOC>50" if v > 50 else "LOC<=50")
    named = compare(labels, G, names, "Senior dev's rule", "LOC>50", "LOC<=50")

    coin = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        cl = []
        for r in rows:
            c = str(cell(r, ci)).strip().lower()
            cl.append(c if c in ("heads", "tails") else None)
        coin = compare(cl, G, names, "Check", "heads", "tails")
    return {"named": named, "coin": coin}


def main():
    path = sys.argv[1]
    res = analyse(path)
    if res["named"] == "DIFFERENT":
        print("The data supports the senior dev: methods over 50 lines differ in smell rates.")
    else:
        print("The data does not support the senior dev: any gap is within noise.")
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
