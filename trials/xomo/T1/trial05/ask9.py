import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyse(header, data):
    ins, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if not h[0].isupper():
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            ins.append(i)
    n = len(data)
    val = [[to_num(r[i]) if i < len(r) else None for i in range(len(header))] for r in data]

    def stats(cols):
        st = {}
        for c in cols:
            xs = sorted(v[c] for v in val if v[c] is not None)
            if not xs:
                st[c] = (0, 1, 1)
                continue
            lo, hi = xs[0], xs[-1]
            m = sum(xs) / len(xs)
            sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5 or 1
            st[c] = (lo, hi - lo or 1, sd)
        return st

    ist, gst = stats(ins), stats(goals)

    def dist(a, b):
        t, k = 0.0, 0
        for c in ins:
            x, y = val[a][c], val[b][c]
            if x is None or y is None:
                continue
            lo, rg, _ = ist[c]
            t += abs((x - y) / rg)
            k += 1
        return t / k if k else 1e9

    K = min(10, n - 1)
    scores = []
    for a in range(n):
        ds = sorted((dist(a, b), b) for b in range(n) if b != a)[:K]
        nb = [b for _, b in ds]
        total = 0.0
        for g in goals:
            x = val[a][g]
            if x is None:
                continue
            ys = sorted(val[b][g] for b in nb if val[b][g] is not None)
            if not ys:
                continue
            med = ys[len(ys) // 2]
            z = (x - med) / gst[g][2]
            total += z * z
        scores.append(total)
    return scores


def main():
    path = sys.argv[1]
    header, data = load(path)
    scores = analyse(header, data)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    print("Rows whose goal values (effort, months, defects, risks) deviate most")
    print("from those of plans with similar inputs:")
    for i in order[:5]:
        print(f"  row {i}: strangeness {scores[i]:.3f}")
    extra = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    for i in extra:
        if 0 <= i < len(scores):
            print(f"  requested row {i}: strangeness {scores[i]:.3f}")
    print("RESULT " + json.dumps({"strange": order[:5]}))


if __name__ == "__main__":
    main()
