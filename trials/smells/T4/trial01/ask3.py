import sys
import json

from ask1 import load, num


def perm_p(a, b, n_perm=5000, seed=0):
    import numpy as np
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return 1.0, 0.0
    obs = a.mean() - b.mean()
    allv = np.concatenate([a, b])
    if allv.std() == 0:
        return 1.0, obs
    rng = np.random.default_rng(seed)
    na = len(a)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(allv)
        d = p[:na].mean() - p[na:].mean()
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1), obs


def compare(header, rows, labels, goals):
    """labels: list of True/False/None per row. Returns verdict and details."""
    details = {}
    ps = []
    for g in goals:
        a, b = [], []
        for r, l in zip(rows, labels):
            if l is None or g >= len(r):
                continue
            v = num(r[g])
            if v is None:
                continue
            v = 1.0 if v > 0 else 0.0
            (a if l else b).append(v)
        p, d = perm_p(a, b)
        ps.append(p)
        details[header[g]] = {
            "n_group": len(a), "n_rest": len(b),
            "rate_group": (sum(a) / len(a)) if a else None,
            "rate_rest": (sum(b) / len(b)) if b else None,
            "p": p,
        }
    alpha = 0.05 / max(1, len(goals))
    verdict = "DIFFERENT" if ps and min(ps) < alpha else "SAME"
    return verdict, details


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    goals = [i for i, h in enumerate(header) if h.endswith("+")]

    loc = idx.get("LOC_method")
    labels = []
    for r in rows:
        v = num(r[loc]) if loc is not None and loc < len(r) else None
        labels.append(None if v is None else v > 50)
    named, nd = compare(header, rows, labels, goals)

    print("Rows with LOC_method > 50 vs the rest:")
    for k, d in nd.items():
        print(f"  {k}: >50 lines n={d['n_group']} rate={d['rate_group']}; "
              f"others n={d['n_rest']} rate={d['rate_rest']}; p={d['p']:.4f}")
    print(f"Verdict: {'the groups differ, the data backs the senior dev' if named == 'DIFFERENT' else 'no real difference'}")

    coin = "SAME"
    ci = idx.get("coin")
    if ci is not None:
        cl = []
        for r in rows:
            c = r[ci].strip().lower() if ci < len(r) else ""
            cl.append(True if c == "heads" else False if c == "tails" else None)
        coin, cd = compare(header, rows, cl, goals)
        print("Check, coin heads vs tails:")
        for k, d in cd.items():
            print(f"  {k}: heads n={d['n_group']} rate={d['rate_group']}; "
                  f"tails n={d['n_rest']} rate={d['rate_rest']}; p={d['p']:.4f}")
        print(f"Coin verdict: {coin}")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
