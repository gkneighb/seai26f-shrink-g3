"""trace.py LIBDIR CSV SEED: print the same trace as trace.lua, from the Python port (harness/ezr.py).
harness/check_ezr.py runs both and compares them line by line."""
import sys, math
libdir, file, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, libdir)
import ezr
the = ezr.the
the.budget = 12

def f(x):
    if isinstance(x, bool): return "true" if x else "false"
    if isinstance(x, (int, float)): return "%.9g" % x
    return str(x)

def out(tag, t): print(" ".join([tag] + [f(v) for v in t]))

tbl = ezr.Tbl(ezr.csv(file))
ix = {id(r): i for i, r in enumerate(tbl.rows)}
ids = lambda rows: [ix[id(r)] for r in rows]

out("rows", [len(tbl.rows), len(tbl.cols.x), len(tbl.cols.y)])
for c in tbl.cols.all: out("col", [c.at, c.name, "sym" if isinstance(c, ezr.Sym) else "num", c.n, c.div()])
for c in tbl.cols.all:
    if isinstance(c, ezr.Num): out("mid", [c.at, c.mid()])
tot = 0
for i, r in enumerate(tbl.rows):
    d = tbl.disty(r); tot += d
    if i < 25: out("disty", [i, d])
out("disty-sum", [tot])
tot = 0
for i in range(1, min(60, len(tbl.rows) - 1) + 1):
    d = tbl.distx(tbl.rows[i - 1], tbl.rows[len(tbl.rows) - i]); tot += d
    if i <= 10: out("distx", [i - 1, d])
out("distx-sum", [tot])

ezr.srand(seed)
out("rand", [ezr.rand() for _ in range(5)] + [ezr.rand(100) for _ in range(5)])
out("shuffle", ezr.shuffle([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]))
out("some", ezr.some([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 4))

ezr.srand(seed)
lo, hi, a, b = tbl.halve()
out("halve", [ix[id(lo)], ix[id(hi)], len(a), len(b)])
out("halve-lo", ids(a)[:30])
out("halve-hi", ids(b)[:30])

ezr.srand(seed)
root = ezr.Node(tbl)
sizes, poles = [], []   # poles: every split's two poles, top down, good half first
def visit(n):
    if n.lo: poles.extend([ix[id(n.a)], ix[id(n.b)]]); visit(n.lo); visit(n.hi)
    else: sizes.append(len(n.here.rows))
visit(root)
out("node-leaves", sizes)
out("node-poles", poles)
out("node-leaf-of", [len(root.leaf(r).here.rows) for r in tbl.rows[:40]])

for budget in (12, 30):
    ezr.srand(seed)
    out("acquirer%d" % budget, ids(tbl.acquirer(budget)))

ezr.srand(seed)
lab = tbl.acquirer(30)
def dump(tag, tree):
    lines = []
    def go(n):
        if n.at is not None:
            lines.append("%d:%s:%d:%s" % (n.at, f(n.v), len(n.here.rows), f(n.mu))); go(n.yes); go(n.no)
        else: lines.append("leaf:%d:%s" % (len(n.here.rows), f(n.mu)))
    go(tree); out(tag, lines)
t1 = ezr.Tree(tbl, lab)
dump("tree30", t1); out("tree30-stats", [t1.leafs, t1.val, t1.loss])
out("tree30-guess-sum", [sum(t1.leaf(tbl, r) for r in tbl.rows)])
acc = [0, 0, math.inf]
def note(p): acc[0] += 1; acc[1] += p.leafs; acc[2] = min(acc[2], p.val)
t1.walk(note)
out("tree30-walk", acc)
t1.show(tbl)
first = tbl.rows[:200]
t2 = ezr.Tree(tbl, first)
dump("tree200", t2); out("tree200-stats", [t2.leafs, t2.val])
t2.show(tbl)
klass = tbl.cols.x[0]

def luastr(v):
    """tostring() as Lua prints a cell."""
    if isinstance(v, bool): return "true" if v else "false"
    if isinstance(v, float): return "%.14g" % v if v != int(v) or abs(v) >= 1e15 else "%.1f" % v
    return str(v)
t3 = ezr.Tree(tbl, first, lambda r: luastr(r[klass.at]), ezr.Sym)
out("treesym-stats", [t3.leafs, t3.val, t3.loss, str(t3.mu)])

W = tbl.wins()
out("wins", [W(r) for r in tbl.rows[:12]])
ezr.srand(seed)
out("holdout", [ix[id(tbl.holdout())] for _ in range(4)])

names, rows2, truth = tbl.cols.names, [], {}
rows2.append(names)
for r in tbl.rows:
    c = list(r)
    g = []
    for y in tbl.cols.y: g.append(r[y.at]); c[y.at] = "?"
    truth[",".join(luastr(r[x.at]) for x in tbl.cols.x)] = g
    rows2.append(c)
t4 = ezr.Tbl(rows2)
ix2 = {id(r): i for i, r in enumerate(t4.rows)}
calls = [0]
def model(xs, ny):
    calls[0] += 1
    return truth[",".join(luastr(v) for v in xs)]
t4.model = model
ezr.srand(seed)
lab4 = t4.acquirer(12)
out("label-acquirer", [ix2[id(r)] for r in lab4])
known = sum(1 for r in t4.rows if r[t4.cols.y[0].at] != "?")
out("label-counts", [calls[0], known, t4.cols.y[0].n])

nn = ezr.adds([3, 1, 4, 1, 5, 9, 2, 6])
out("num", [nn.n, nn.mu, nn.div(), nn.norm(4), nn.dist(1, 9), nn.dist("?", 9)])
nn.add(9, -1); out("num-less", [nn.n, nn.mu, nn.div()])
part = ezr.adds([3, 1, 4]); rest = ezr.adds([3, 1, 4, 1, 5, 9, 2, 6]) - part
out("num-sub", [rest.n, rest.mu, rest.div()])
s = ezr.adds(["a", "b", "a", "c", "a", "?"], ezr.Sym())
out("sym", [s.n, s.mid(), s.div(), s.dist("a", "b"), s.dist("a", "a")])
s2 = s - ezr.adds(["a", "b"], ezr.Sym()); out("sym-sub", [s2.n, s2.div()])
copy = tbl.clone(tbl.rows[:50])
copy.sub(copy.rows[6]); copy.sub(copy.rows[0])
out("tbl-sub", [len(copy.rows), copy.cols.y[0].n, copy.cols.y[0].mu, copy.cols.y[0].div()])
out("show", [ezr.show(3.14159), ezr.show(15.0), ezr.show([1, 2.5, "a"]), ezr.show(0.005), ezr.show(-2.675)])

ezr.srand(seed)
res = {}
for shift in (0, 0.4, 2, 5):
    xs = sorted(ezr.rand() * 10 for _ in range(40))
    ys = sorted(ezr.rand() * 10 + shift for _ in range(40))
    out("stats%s" % f(shift), [ezr.cohen(xs, ys), ezr.ks(xs, ys), ezr.cliffs(xs, ys), ezr.same(xs, ys)])
    res["t%s" % f(shift)] = ys
rk = ezr.ranks(res)
out("ranks-winners", rk["winners"])
out("ranks", [rk["ranks"][k] for k in ("t0", "t0.4", "t2", "t5")])
rk = ezr.ranks(res, True)
out("ranks-big", [rk["ranks"][k] for k in ("t0", "t0.4", "t2", "t5")])
