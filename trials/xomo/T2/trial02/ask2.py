import sys
import json
from ask1 import load, goal_indices, to_num


def input_columns(header):
    gi = set(goal_indices(header))
    return [i for i, h in enumerate(header)
            if i not in gi and h and h[-1] != "X"]


def column_kinds(header, data, cols):
    kinds = {}
    for i in cols:
        if header[i][0].isupper():
            nums = [to_num(r[i]) for r in data if i < len(r)]
            nums = [x for x in nums if x is not None]
            if nums:
                kinds[i] = ("num", min(nums), max(nums))
            else:
                kinds[i] = ("sym", None, None)
        else:
            kinds[i] = ("sym", None, None)
    return kinds


def distance(a, b, kinds):
    d = 0.0
    n = 0
    for i, (kind, lo, hi) in kinds.items():
        x = a[i] if i < len(a) else "?"
        y = b[i] if i < len(b) else "?"
        n += 1
        if x in ("?", "") or y in ("?", ""):
            d += 1.0
            continue
        if kind == "num":
            fx, fy = to_num(x), to_num(y)
            if fx is None or fy is None:
                d += 1.0
                continue
            span = hi - lo
            diff = abs(fx - fy) / span if span else 0.0
            d += diff * diff
        else:
            d += 0.0 if x == y else 1.0
    return (d / n) ** 0.5 if n else 0.0


def predict(header, data, target, train, kinds, gi, k=5):
    ranked = sorted((distance(data[target], data[r], kinds), r) for r in train if r != target)
    near = ranked[:k]
    out = {}
    if not near:
        return {header[g]: 0.0 for g in gi}
    ws = [1.0 / (d + 1e-6) for d, _ in near]
    tot = sum(ws)
    for j, g in enumerate(gi):
        out[header[g]] = round(sum(w * to_num(data[r][g]) for w, (_, r) in zip(ws, near)) / tot, 4)
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    gi = goal_indices(header)
    cols = input_columns(header)
    kinds = column_kinds(header, data, cols)

    def goals(r):
        return [to_num(data[r][g]) if g < len(data[r]) else None for g in gi]

    train = [r for r in range(len(data)) if all(x is not None for x in goals(r))]
    targets = [r for r in range(len(data)) if all(x is None for x in goals(r))]
    for a in sys.argv[2:]:
        for p in a.replace(",", " ").split():
            try:
                v = int(p)
            except ValueError:
                continue
            if 0 <= v < len(data) and v not in targets:
                targets.append(v)
    targets.sort()

    guesses = {}
    print("Guessed goals (weighted 5-nearest-neighbour on similar costed plans)")
    for t in targets:
        g = predict(header, data, t, train, kinds, gi)
        guesses[str(t)] = g
        print("row", t, " ".join("%s=%s" % (k, v) for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
