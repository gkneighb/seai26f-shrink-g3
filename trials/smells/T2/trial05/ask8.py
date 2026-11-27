import sys
import json
from ask1 import load
from ask2 import val, is_missing, predict


def flags(header, rows, n):
    g = predict(header, rows, [n])[str(n)]
    return sum(g.values()), g


def candidates(rows, i):
    m = {}
    for r in rows:
        if i < len(r) and not is_missing(r[i]):
            m.setdefault(val(r[i]), r[i])
    keys = sorted(m)
    if len(keys) > 14:
        keys = sorted({keys[min(len(keys) - 1, int(len(keys) * q / 14))] for q in range(15)} | {keys[0], keys[-1]})
    return [(k, m[k]) for k in keys]


def pretty(v, raw):
    if raw.strip().lower() in ("true", "false"):
        return raw.strip().lower()
    return int(v) if float(v).is_integer() else v


def solve(header, rows, n):
    goals = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    rows = [list(r) for r in rows]
    cur, _ = flags(header, rows, n)
    changes = {}
    if cur == 0:
        return changes, 0
    spans = {}
    for i in feats:
        vs = [val(r[i]) for r in rows if i < len(r) and not is_missing(r[i])]
        spans[i] = ((max(vs) - min(vs)) if vs else 0) or 1.0
    for _ in range(4):
        opts = []
        for i in feats:
            if i >= len(rows[n]):
                continue
            old = val(rows[n][i]) if not is_missing(rows[n][i]) else 0.0
            for v, raw in candidates(rows, i):
                if v == old:
                    continue
                saved = rows[n][i]
                rows[n][i] = raw
                f, _g = flags(header, rows, n)
                rows[n][i] = saved
                opts.append((f, abs(v - old) / spans[i], i, v, raw))
        if not opts:
            break
        zero = [o for o in opts if o[0] == 0]
        if zero:
            f, c, i, v, raw = min(zero, key=lambda o: (o[1], o[2]))
            rows[n][i] = raw
            changes[header[i]] = pretty(v, raw)
            return changes, 0
        better = [o for o in opts if o[0] < cur]
        if not better:
            break
        f, c, i, v, raw = min(better, key=lambda o: (o[0], o[1], o[2]))
        rows[n][i] = raw
        changes[header[i]] = pretty(v, raw)
        cur = f
    return changes, cur


def main():
    header, rows = load(sys.argv[1])
    n = int(sys.argv[2])
    cur, g = flags(header, rows, n)
    print(f"Row {n} currently predicted flags: {g}")
    changes, left = solve(header, rows, n)
    if not changes and cur == 0:
        print("Already un-flagged; no change needed.")
    else:
        for k, v in changes.items():
            print(f"Change {k} to {v}")
        if left:
            print("Warning: this change does not fully un-flag the method.")
        else:
            print("With this change neither Long Method nor Feature Envy is predicted.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
