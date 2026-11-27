import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h[-1] in "+-":
            goals.append(i)
        elif h[-1] == "X":
            continue
        else:
            feats.append((i, h[0].isupper()))
    return feats, goals


def num(v):
    try:
        return float(v)
    except ValueError:
        return None


def predict_rows(header, rows, targets, k=5):
    feats, goals = roles(header)
    train = [r for j, r in enumerate(rows)
             if j not in targets and all(num(r[g]) is not None for g in goals)]
    rng = {}
    for i, isnum in feats:
        if isnum:
            vals = [num(r[i]) for r in rows if i < len(r) and num(r[i]) is not None]
            if vals:
                rng[i] = (min(vals), max(vals))
    def dist(a, b):
        d = 0.0
        for i, isnum in feats:
            x = a[i] if i < len(a) else "?"
            y = b[i] if i < len(b) else "?"
            if x == "?" or y == "?" or x == "" or y == "":
                d += 1
            elif isnum:
                xv, yv = num(x), num(y)
                if xv is None or yv is None or i not in rng:
                    d += 1
                else:
                    lo, hi = rng[i]
                    s = (hi - lo) or 1.0
                    d += ((xv - yv) / s) ** 2
            else:
                d += 0 if x == y else 1
        return d ** 0.5
    out = {}
    for j in sorted(targets):
        r = rows[j]
        if not train:
            out[str(j)] = {header[g]: 0 for g in goals}
            continue
        ds = sorted(((dist(r, t), n) for n, t in enumerate(train)))[:k]
        ws = [1.0 / (d + 1e-3) for d, _ in ds]
        tot = sum(ws)
        res = {}
        for g in goals:
            res[header[g]] = round(sum(w * num(train[n][g]) for w, (_, n) in zip(ws, ds)) / tot, 4)
        out[str(j)] = res
    return out


def main():
    header, rows = load(sys.argv[1])
    _, goals = roles(header)
    if len(sys.argv) > 2:
        targets = {int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()}
        targets = {t for t in targets if 0 <= t < len(rows)}
    else:
        targets = {j for j, r in enumerate(rows)
                   if all(g >= len(r) or r[g] == "?" for g in goals)}
    guesses = predict_rows(header, rows, targets)
    print("Guessed goals (nearest-neighbour estimates from costed projects):")
    for j, g in guesses.items():
        print("row", j, g)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
