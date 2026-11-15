#!/usr/bin/env python3 -B
"""
eg6.py: statistics and ranking. A port of ezr-eg6.lua.

USAGE: python3 eg6.py [--key=val ...] [test ...]

OPTIONS: (defaults below are parsed into `the`):
  --file   data file             = data/auto93.csv
  --seed   random seed           = 1234567891
  --round  decimals shown        = 2
  --p      minkowski coefficient = 2
  --few    sample size for cheap guesses = 128
  --stop   min rows before a split halts = 32
  --leaf   tree: min rows in one leaf = 3
  --maxd   tree: max depth       = 4
  --budget acquire: max labels   = 50
  --check  holdout: test rows labelled = 5
  --keepf  acquire: pool kept per cull = 0.66
  --more   acquire: labels per round = 4
  -h       print this help
"""
import os, sys; sys.dont_write_bytecode = True
from math import floor, sqrt
from types import SimpleNamespace as o

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("eg0", "eg1", "eg2", "eg3", "eg4", "eg5"):
  sys.path.insert(0, os.path.join(HERE, "..", d))
from rand import rand, srand
import eg1, eg2, eg3, eg4, eg5
from eg1 import adds, say, thing, TINY
from eg2 import cells
from eg3 import some

def settings(doc):
  import re
  pat = r"--(\w+)\s+[^=\n]*=\s*(\S+)"
  return o(**{k: thing(v) for k, v in re.findall(pat, doc)})

#--------------------------------------------------- statistics
# Is that gap real, or is it noise? Three cheap tests, each
# asking a different question; `same` says yes only when all
# three agree. Every test takes SORTED lists.

# lua: function cohen(xs,ys,    x,y,n,m,sd)
#        x, y = adds(xs), adds(ys)
#        n, m = x.n, y.n
#        sd = sqrt(((n-1)*x:div()^2 + (m-1)*y:div()^2)/(n+m-2))
#        return abs(x.mu - y.mu) / (sd + TINY) end
def cohen(xs, ys):
  "Gap between the MEANS, in pooled standard deviations."
  x, y = adds(xs), adds(ys)
  n, m = x.n, y.n
  sd = sqrt(((n-1) * x.div()**2 + (m-1) * y.div()**2) / (n + m - 2))
  return abs(x.mu - y.mu) / (sd + TINY)

# lua: function ks(xs,ys,    nx,ny,d,p,q,v)
#        nx, ny  = #xs, #ys
#        d, p, q = 0, 0, 0
#        while p < nx and q < ny do
#          v = min(xs[p+1], ys[q+1])
#          while p < nx and xs[p+1] == v do p = p + 1 end
#          while q < ny and ys[q+1] == v do q = q + 1 end
#          d = max(d, abs(p / nx - q / ny)) end
#        return d / ((nx + ny) / (nx * ny)) ^ 0.5 end
def ks(xs, ys):
  """Widest gap between the two cdfs, in critical units: over
  1.36 means different at the 95% level. Two pointers walk the
  merged values once, so it is linear, not quadratic."""
  nx, ny = len(xs), len(ys)
  d = p = q = 0
  while p < nx and q < ny:
    v = min(xs[p], ys[q])
    while p < nx and xs[p] == v: p += 1
    while q < ny and ys[q] == v: q += 1
    d = max(d, abs(p / nx - q / ny))
  return d / ((nx + ny) / (nx * ny)) ** 0.5

# lua: function cliffs(xs,ys,    gt,lt,j,k)
#        gt, lt, j, k = 0, 0, 0, 0
#        for _, x in ipairs(xs) do
#          while j < #ys and ys[j+1] <  x do j = j + 1; k = j end
#          while k < #ys and ys[k+1] == x do k = k + 1 end
#          gt = gt + j; lt = lt + #ys - k end
#        return abs(gt - lt) / (#xs * #ys) end
def cliffs(xs, ys):
  """How lopsided the pairwise comparisons are; 0..1. j counts
  ys below x, k counts ys at or below x; both only advance, so
  the n*m pairs are tallied in n+m steps."""
  gt = lt = j = k = 0
  for x in xs:
    while j < len(ys) and ys[j] < x: j += 1; k = j
    while k < len(ys) and ys[k] == x: k += 1
    gt += j
    lt += len(ys) - k
  return abs(gt - lt) / (len(xs) * len(ys))

# lua: function same(xsort,ysort,Cohen,Ks,Cliffs)
#        return cohen( xsort,ysort) <= (Cohen  or .35)
#           and cliffs(xsort,ysort) <= (Cliffs or .195)
#           and ks(    xsort,ysort) <= (Ks     or 1.36) end
def same(xs, ys, Cohen=.35, Ks=1.36, Cliffs=.195):
  "No real difference only if all three tests agree."
  # `and` is lazy: the first test to say "different" ends it
  return (cohen(xs, ys) <= Cohen
          and cliffs(xs, ys) <= Cliffs
          and ks(xs, ys) <= Ks)

# lua: function ranks(d,big,    mid,dd,sign,out,win,rank,best)
#        mid = function(t) return t[floor(#t / 2) + 1] end
#        dd  = {}; for k,v in pairs(d) do dd[k] = sorted(v) end
#        sign = big and -1 or 1
#        out, win, rank, best = {}, {}, -1, nil
#        for _, k in ipairs(keysort(keys(dd),
#                      function(k) return sign*mid(dd[k]) end)) do
#          if best == nil or not same(dd[best], dd[k]) then
#            rank, best = rank + 1, k end
#          if rank == 0 then win[1+#win] = k end
#          out[k] = rank end
#        return {winners=win, ranks=out} end
def ranks(d, big=False):
  """Treatments by median, best first. A new rank starts only
  when a treatment is not `same` as the head of the current
  rank; ties share it. Rank 0 is the set of winners."""
  mid = lambda t: t[len(t) // 2]
  dd = {k: sorted(v) for k, v in d.items()}
  sign = -1 if big else 1
  out, win, rank, best = {}, [], -1, None
  # keys sorted first, then stably by median: ties go by name
  for k in sorted(sorted(dd), key=lambda k: sign * mid(dd[k])):
    if best is None or not same(dd[best], dd[k]):
      rank, best = rank + 1, k
    if rank == 0: win.append(k)
    out[k] = rank
  return o(winners=win, ranks=out)

#------------------------------------------------- rows vs rows
class Tbl(eg5.Tbl):
  "Week 5's table, plus row-vs-row domination and a grader."

  # lua: function TBL.dominates(i,r1,r2,    d1,d2,better,worse)
  #        if i.model then i:disty(r1); i:disty(r2) end
  #        better, worse = false, false
  #        for _,y in ipairs(i.cols.y) do
  #          d1 = abs(y:norm(r1[y.at]) - y.heaven)
  #          d2 = abs(y:norm(r2[y.at]) - y.heaven)
  #          if d1 < d2 then better = true end
  #          if d1 > d2 then worse  = true end end
  #        return better and not worse end
  def dominates(i, r1, r2):
    "r1 no worse on every goal, better on at least one."
    if i.model: i.disty(r1); i.disty(r2)      # buy goals if needed
    better = worse = False
    for y in i.cols.y:
      d1 = abs(y.norm(r1[y.at]) - y.heaven)
      d2 = abs(y.norm(r2[y.at]) - y.heaven)
      if d1 < d2: better = True
      if d1 > d2: worse = True
    return better and not worse

  # lua: function TBL.wins(i,rows,    ys,lo,b4)
  #        ys = sorted(map(rows or i.rows, i:Y()))
  #        lo, b4 = ys[1], ys[floor(#ys/2)+1]
  #        return function(r)
  #          return max(-100, min(100,
  #            100*(1 - (i:disty(r)-lo) / (b4-lo+TINY)))) end end
  def wins(i, rows=None):
    "Grader: 100 = the pool's best row, 0 = its median row."
    ys = sorted(map(i.Y(), rows or i.rows))
    lo, b4 = ys[0], ys[len(ys) // 2]
    return lambda r: max(-100, min(100,
      100 * (1 - (i.disty(r) - lo) / (b4 - lo + TINY))))

#--------------------------------------------- check your port
# 1. Any order gives the same answer: all three must say "same".
#    Cheapest first is cliffs (Lua: cliffs 11us, ks 25us, cohen
#    32us), not cohen as the source suggests. Laziness pays
#    because most pairs differ, and the first test to say
#    "different" stops the rest. See test_order.
# 2. At 16, yes: the 0.3 shift is still caught, though ks is
#    borderline (1.06-2.3 vs its 1.36 line). At 3, ks can never
#    pass 1.36 (max 1.22), and two bags from the SAME source are
#    called "different" 153/200 times. Three repeats is an
#    anecdote, not a result. See test_small.
# 3. c joins the winners at a shift of 0.08, about a quarter of
#    a standard deviation: the biggest gap `same` calls a tie;
#    0.09 is the smallest it calls real. See test_gap.
# 4. For one number: dominates can't decide 25 of 64 pairs, a
#    front of 5 rows isn't a decision, and acquire, Tree and
#    wins all need one number. Pareto zoom says the good rows
#    clump near the ideal corner, so aiming at it works.
#    Against: its weights were never chosen by anyone, and it
#    hides the trade-offs between goals. Search with disty;
#    report the front. See test_fronts.

#------------------------------------------------------- demos
def bag(n, add=0):
  "n numbers in 0..1, each shifted by `add`."
  return sorted(rand() + add for _ in range(n))

def again(xs, e, add=0):
  "The same bag through a shakier instrument: +/- e, then +add."
  return sorted(v + add + e * (2 * rand() - 1) for v in xs)

def tf(b): return "true" if b else "false"     # lua's tostring

def test_same():
  "three tests; all must agree before 'same'"
  xs = bag(256)
  ys, zs = again(xs, 0.02), again(xs, 0.02, 0.3)
  for nm, b in (("y", ys), ("z", zs)):
    print(f"x vs {nm}: cohen {cohen(xs, b):.2f} cliffs"
          f" {cliffs(xs, b):.2f} ks {ks(xs, b):.2f} ->"
          f" same={tf(same(xs, b))}")
  assert same(xs, ys)                  # noise is not news
  assert not same(xs, zs)              # but a real gap is

def test_ranks():
  "rank treatments; same-as-above shares a rank"
  xs = bag(256)
  d = dict(a=xs, b=again(xs, 0.02), c=again(xs, 0.02, 0.25),
           d=again(xs, 0.02, 0.6))
  r = ranks(d)
  print("ranks: " + say(r.ranks))
  print("rank 0: " + say(sorted(r.winners)))
  assert len(r.winners) == 2           # a and b tie
  assert r.ranks["a"] == 0 and r.ranks["b"] == 0
  assert r.ranks["c"] > 0 and r.ranks["d"] > r.ranks["c"]

def test_dominate():
  "pairwise domination; and how often it ties"
  t = Tbl(cells(the.file))
  y = t.Y()
  n = tie = 0
  for _ in range(64):
    a, b = t.rows[rand(len(t.rows)) - 1], t.rows[rand(len(t.rows)) - 1]
    if t.dominates(a, b): w = y(a) < y(b)
    elif t.dominates(b, a): w = y(b) < y(a)
    else: w, tie = True, tie + 1
    if w: n += 1
  print(f"dominate agrees with disty {n}/64;"
        f" indecisive on {tie} pairs")
  assert n == 64                       # when it speaks, it agrees
  assert tie > 0                       # but often it will not speak

def test_fronts():
  "the non-dominated front, vs the disty ranking"
  t = Tbl(cells(the.file))
  pool = some(t.rows, 64)
  front, rest = [], []
  for r in pool:
    ok = not any(t.dominates(r2, r) for r2 in pool)
    (front if ok else rest).append(r)
  mu = lambda rows: adds(map(t.Y(), rows)).mu
  print(f"front {len(front)} of {len(pool)} rows: mean disty"
        f" {mu(front):.3f} vs {mu(rest):.3f}")
  assert 1 <= len(front) < len(pool)
  assert mu(front) < mu(rest)          # front is the good end
  for r in front:                      # and nothing beats it
    for r2 in pool: assert not t.dominates(r2, r)

def test_wins():
  "grade a search: 100 = best, 0 = median row"
  t = Tbl(cells(the.file))
  lab = t.acquirer(the.budget - the.check)
  W = t.wins()
  w, w2 = W(lab[0]), W(t.rows[rand(len(t.rows)) - 1])
  print(f"acquire wins {w:.0f} ({len(lab)} labels of {len(t.rows)}"
        f" rows); a random row wins {w2:.0f}")
  assert -100 <= w <= 100
  assert w > 50                        # lands near the best
  assert w > w2                        # and beats a lucky dip

#------------------------------------------- check-your-port demos
def test_order():
  "check 1: cost of each test, 256 vs 256"
  import timeit
  xs = bag(256)
  zs = again(xs, 0.02, 0.3)
  for f in (cohen, cliffs, ks):
    us = timeit.timeit(lambda: f(xs, zs), number=500) / 500 * 1e6
    print(f"{f.__name__:6} {us:.0f}us")

def test_small():
  "check 2: shrink the bags; who still notices a 0.3 shift"
  for n in (256, 16, 3):
    srand(the.seed)
    xs = bag(n)
    zs = again(xs, 0.02, 0.3)
    fa = sum(not same(bag(n), bag(n)) for _ in range(200))
    print(f"n={n:3}: ks {ks(xs, zs):.2f} same={tf(same(xs, zs))};"
          f" same-source called different {fa}/200")

def test_gap():
  "check 3: the largest shift at which c still ties the winners"
  for g in [x / 100 for x in range(25, -1, -1)]:
    srand(the.seed)
    xs = bag(256)
    d = dict(a=xs, b=again(xs, 0.02), c=again(xs, 0.02, g),
             d=again(xs, 0.02, 0.6))
    if ranks(d).ranks["c"] == 0: break
  print(f"c joins the winners at a shift of {g:.2f}")

def test_egs():
  "list this week's demos"
  for k, f in sorted(EGS.items()):
    print(f"{k:<10} {f.__doc__ or ''}")

def test_all():
  "all the demos; fail if any of them do"
  bad = 0
  for k, f in sorted(EGS.items()):
    if k in ("all", "egs", "repl"): continue
    srand(the.seed)
    try: f()
    except Exception as e: bad += 1; print(f"FAIL {k}: {e!r}")
  print(f"failures: {bad}")
  assert bad == 0

def sync():
  "Push shared settings into every upstream module; see eg3."
  for mod in (eg1, eg2, eg3, eg4, eg5):
    for k, v in vars(the).items():
      if hasattr(mod.the, k): setattr(mod.the, k, v)

def main(funs):
  if "-h" in sys.argv: return print(__doc__)
  for a in sys.argv[1:]:
    if a[:2] == "--" and "=" in a:
      k, v = a[2:].split("=", 1)
      if k in vars(the): setattr(the, k, thing(v))
  sync()
  for a in sys.argv[1:]:
    if (n := "test_" + a) in funs:
      srand(the.seed); funs[n]()

the = settings(__doc__)
EGS = {k[5:]: v for k, v in list(globals().items())
       if k.startswith("test_")}

if __name__ == "__main__": main(globals())
