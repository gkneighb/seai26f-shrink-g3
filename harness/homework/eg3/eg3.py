#!/usr/bin/env python3 -B
"""
eg3.py: clustering by poles. A port of ezr-eg3.lua.

USAGE: python3 eg3.py [--key=val ...] [test ...]

OPTIONS: (defaults below are parsed into `the`):
  --file   data file             = data/auto93.csv
  --seed   random seed           = 1234567891
  --round  decimals shown        = 2
  --p      minkowski coefficient = 2
  --few    sample size for cheap guesses = 128
  --stop   min rows before a split halts = 32
  -h       print this help
"""
import os, sys; sys.dont_write_bytecode = True
from types import SimpleNamespace as o

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("eg0", "eg1", "eg2"):
  sys.path.insert(0, os.path.join(HERE, "..", d))
from rand import rand, srand
import eg1, eg2
from eg1 import say, thing, TINY
from eg2 import cells, minkowski

def settings(doc):
  import re
  pat = r"--(\w+)\s+[^=\n]*=\s*(\S+)"
  return o(**{k: thing(v) for k, v in re.findall(pat, doc)})

#------------------------------------------------------ sampling
# lua: function shuffle(lst,    t,j)
#        t = copy(lst)
#        for at = #t, 2, -1 do
#          j = rand(at); t[at],t[j] = t[j],t[at] end
#        return t end
def shuffle(lst):
  """Fisher-Yates; copies first, so the input survives.

  Hand-ported, not random.shuffle, because the point is to burn
  the same rand() calls in the same order as the Lua. Swap that
  out and every number below drifts.
  """
  t = list(lst)
  for at in range(len(t), 1, -1):
    j = rand(at)                      # lua rand(at) is 1..at
    t[at - 1], t[j - 1] = t[j - 1], t[at - 1]
  return t

# lua: function some(lst,k,    t)
#        t = shuffle(lst)
#        for at = #t, min(k,#t)+1, -1 do t[at] = nil end
#        return t end
def some(lst, k):
  "k items at random -- or all of them, if k is too big."
  return shuffle(lst)[:min(k, len(lst))]

#------------------------------------------------------ clusters
class Tbl(eg2.Tbl):
  """Last week's table, plus this week's two poles.

  Subclassed rather than copied: `distx`, `disty`, `add` and the
  `Cols` machinery all arrive from eg2 and cannot drift.
  """

  # lua: function TBL.clone(i,rows,    u)
  #        u = adds(rows, Tbl{i.cols.names})
  #        u.model = i.model
  #        return u end
  def clone(i, rows=None):
    "Same header, fresh summaries."
    u = Tbl([i.cols.names])
    u.model = i.model
    for row in (rows or []): u.add(row)
    return u

  # lua: function TBL.poles(i,rows,lo,hi,    far,c)
  #        far = function(r,    t)
  #                t = keysort(rows, function(z)
  #                      return i:distx(z, r) end)
  #                return t[#t] end
  #        lo = lo or far(rows[rand(#rows)])
  #        hi = hi or far(lo)
  #        if i:disty(lo) > i:disty(hi) then lo, hi = hi, lo end
  #        c = i:distx(lo, hi) + TINY
  #        return function(r) return (i:distx(lo,r)^2 + c*c
  #                 - i:distx(hi,r)^2) / (2*c) end, lo, hi end
  def poles(i, rows, lo=None, hi=None):
    """Two far poles, and the projector that ranks rows between
    them. Best pole first.

    fastmap: one row at random, its farthest neighbour is one
    pole, that pole's farthest neighbour is the other. Two
    sweeps and we hold roughly the longest line through the data.
    """
    def far(r):
      # keysort -> sorted: both are stable and both call the key
      # once per row, so the tie order matches.
      return sorted(rows, key=lambda z: i.distx(z, r))[-1]
    if lo is None: lo = far(rows[rand(len(rows)) - 1])
    if hi is None: hi = far(lo)
    # the only two disty calls in the whole split: see answer 2
    if i.disty(lo) > i.disty(hi): lo, hi = hi, lo
    c = i.distx(lo, hi) + TINY
    def project(r):
      # cosine rule: the leg of r along the lo->hi line
      return (i.distx(lo, r) ** 2 + c * c
              - i.distx(hi, r) ** 2) / (2 * c)
    return project, lo, hi

  # lua: function TBL.halve(i,rows,    fun,a,b,n)
  #        rows = rows or i.rows
  #        fun, a, b = i:poles(some(rows, the.few))
  #        rows = keysort(rows, fun)
  #        n = floor(#rows / 2)
  #        return a, b, slice(rows,1,n), slice(rows,n+1) end
  def halve(i, rows=None):
    "Split on the far poles, best half first."
    if rows is None: rows = i.rows
    # sample first, then poles: Lua evaluates the argument before
    # the call, and both draw on rand(), so the order is load-
    # bearing for reproducing its numbers.
    sample = some(rows, the.few)
    fun, a, b = i.poles(sample)
    rows = sorted(rows, key=fun)
    n = len(rows) // 2
    return a, b, rows[:n], rows[n:]

class Node:
  """A binary chop through data space: log-many splits deep, no
  centroids, no k, and only two labels per split."""

  # lua: function Node(tbl,rows,    recurse)
  #        function recurse(rows,    node,a,b,lo,hi)
  #          node = new(NODE, {here=tbl:clone(rows), a=nil,
  #                            b=nil, lo=nil, hi=nil})
  #          if #rows >= 2 * the.stop then
  #            a, b, lo, hi = tbl:halve(rows)
  #            node.a, node.b = a, b
  #            if #lo > 0 and #hi > 0 then
  #              node.lo, node.hi = recurse(lo), recurse(hi) end end
  #          return node end
  #        return recurse(rows or tbl.rows) end
  def __init__(i, tbl, rows=None):
    i.here = tbl.clone(rows if rows is not None else tbl.rows)
    i.a = i.b = i.lo = i.hi = None
    rows = rows if rows is not None else tbl.rows
    if len(rows) >= 2 * the.stop:
      a, b, lo, hi = tbl.halve(rows)
      i.a, i.b = a, b
      if lo and hi:
        # lo before hi: Lua's multiple assignment evaluates left
        # to right, and each subtree draws on rand().
        i.lo = Node(tbl, lo)
        i.hi = Node(tbl, hi)

  # lua: function NODE.leaf(i,row,    t)
  #        while i.lo do
  #          t = i.here
  #          i = t:distx(row, i.a) <= t:distx(row, i.b)
  #              and i.lo or i.hi end
  #        return i end
  def leaf(i, row):
    """Walk a row down to its leaf, taking the nearer pole.

    "Nearer pole" is algebraically the MIDPOINT cut x <= c/2,
    while halve() cut at the MEDIAN projection, so this does not
    invert halve(): 119 of 398 rows arrive somewhere else.
    Ported faithfully; see test_walk and the README.
    """
    while i.lo:
      t = i.here
      i = i.lo if t.distx(row, i.a) <= t.distx(row, i.b) else i.hi
    return i

  def walk(i):
    "Every leaf below here, left to right."
    if i.lo:
      yield from i.lo.walk()
      yield from i.hi.walk()
    else:
      yield i

#--------------------------------------------- check your port
# 1. Hardly at all. test_few scores every row against the
#    --few=128 split: 396/398 agree at --few=8 and 396/398 at
#    --few=512, so two rows out of 398 change sides, even
#    though the poles are different rows every time (disty
#    0.24/0.64 at few=8 against 0.66/0.95 at 512).
#    Why so little? The poles only fix a DIRECTION. Slide either
#    one along the same line and every projection shifts by the
#    same amount, so the ORDER is unchanged, and order is all a
#    median split uses. Any far pair in a long thin cloud points
#    much the same way, so the direction survives a sample 16x
#    smaller. And the cut is floor(n/2) whatever you found, so
#    the sizes cannot move either; only rows already sitting at
#    the median are close enough to cross.
# 2. TWO rows: lo and hi, in the one line that orders the
#    poles. Compare distx: every one of the 398 rows gets
#    distx'd (the projector alone touches each of them twice), so
#    one halve() reads the goals of 2 rows and the x columns of
#    all 398, or 1 row in 199. Counted, not estimated: test_cost
#    shadows distx/disty on the instance and prints
#    {:distx 1053 :disty 2 :few 128}.
#    Why that will matter: once a goal read costs money, the 2 is
#    the entire price of a split and the 1053 x-distances are
#    free. The whole 8-leaf tree costs 14 labels, 3.5% of the
#    rows, so the structure is nearly free and the budget goes
#    only on deciding which way is up.
# 3. Predicted 8, before running --node. A split needs
#    n >= 2*stop = 64, so 398 -> 199 -> 99 -> 49, and 49 < 64
#    stops it: three levels of halving, 2^3 = 8 leafs. (The
#    halves are floor/ceil, so one side goes 199 -> 99+100 and
#    the tree is not quite balanced. Still 8, because every
#    branch runs out of rows at the same depth.) test_leafs makes
#    the same prediction from the sizes alone and asserts it
#    against the tree that gets built.
# 4. The triangle: r off the line, the poles at its two ends,
#    and x the foot of the perpendicular dropped from r.
#
#    |            r
#    |           /|
#    |          / | b
#    |         /  |
#    |      a /   |
#    |       / A _|
#    |   lo +-----+--------- hi
#    |      |<-x->|
#    |      |<----- c ---->|
#
#    a = d(lo,r), b = d(hi,r), c = d(lo,hi), and A is the angle
#    at lo. The cosine rule on A gives b^2 = a^2 + c^2 -
#    2ac*cos(A). The projection we want is the adjacent leg,
#    x = a*cos(A), so solve that for a*cos(A) and substitute:
#    x = (a^2 + c^2 - b^2) / (2c), which is the code.
#    x < 0 needs cos(A) < 0, an obtuse angle at lo, so r lies
#    BEHIND lo, off the end of the line rather than between the
#    poles, meaning lo was not really an extreme in r's
#    direction. test_proj finds 2 such rows of 1194 projections.
#    gloss3's triangle matches this one, and reads a negative x
#    the same way: "outside the poles entirely, which fastmap's
#    approximation happily allows".

#------------------------------------------------------- demos
def test_half():
  "split on far poles; better pole first"
  t = Tbl(cells(the.file))
  a, b, lo, hi = t.halve(t.rows)
  print(say(dict(lo=len(lo), hi=len(hi),
                 a=t.disty(a), b=t.disty(b))))
  assert len(lo) + len(hi) == len(t.rows)   # rows conserved
  assert t.disty(a) <= t.disty(b)           # best pole first

def test_node():
  "tree of halves; rows conserved in leafs"
  t = Tbl(cells(the.file))
  nd = Node(t)
  leafs = list(nd.walk())
  n = sum(len(x.here.rows) for x in leafs)
  print(say(dict(leafs=len(leafs), rows=n,
                 leaf1=t.disty(nd.leaf(t.rows[0]).here.rows[0]))))
  assert n == len(t.rows) and len(leafs) > 1

def test_cost():
  """check 2: count the distx/disty calls in one halve()"""
  t = Tbl(cells(the.file))
  n, few = len(t.rows), min(the.few, len(t.rows))
  hits, raw = dict(x=0, y=0), (t.distx, t.disty)
  # shadow the bound methods on the INSTANCE, so poles() -- which
  # calls i.distx -- is counted without touching eg2.
  t.distx = lambda *a: (hits.update(x=hits["x"] + 1), raw[0](*a))[1]
  t.disty = lambda *a: (hits.update(y=hits["y"] + 1), raw[1](*a))[1]
  t.halve(t.rows)
  want = 2 * few + 1 + 2 * n            # far x2, then c, then project
  print(say(dict(few=the.few, distx=hits["x"], disty=hits["y"]))
        + f" = 2*{few} + 1 + 2*{n} = {want}")
  assert hits["y"] == 2                 # only lo and hi are labelled
  assert hits["x"] == want

def test_leafs():
  "check 3: predict the leaf count from the sizes alone"
  def predict(n):
    if n < 2 * the.stop: return 1
    return predict(n // 2) + predict(n - n // 2)
  t = Tbl(cells(the.file))
  got = len(list(Node(t).walk()))
  print(say(dict(stop=the.stop, predicted=predict(len(t.rows)), built=got)))
  assert predict(len(t.rows)) == got

def test_proj():
  "check 4: the projector puts lo at 0, hi at c -- and some rows outside"
  t = Tbl(cells(the.file))
  under = over = seen = 0
  def rec(rows):
    nonlocal under, over, seen
    if len(rows) < 2 * the.stop: return
    f, a, b = t.poles(some(rows, the.few))
    w = t.distx(a, b) + TINY
    xs = [f(r) for r in rows]
    seen += len(xs)
    under += sum(1 for x in xs if x < 0)
    over += sum(1 for x in xs if x > w)
    rows = sorted(rows, key=f); n = len(rows) // 2
    rec(rows[:n]); rec(rows[n:])
  srand(the.seed)                 # walk the SAME tree Node() builds
  rec(t.rows)
  srand(the.seed)                 # and re-draw the root poles to check them
  fun, lo, hi = t.poles(some(t.rows, the.few))
  c = t.distx(lo, hi) + TINY
  assert abs(fun(lo)) < 1e-6 and abs(fun(hi) - c) < 1e-6
  print(say(dict(few=the.few, projections=seen))
        + f" outside the line: x<0 {under}, x>c {over}")

def test_walk():
  "extra: can leaf() land a row somewhere halve() did not put it?"
  t = Tbl(cells(the.file))
  srand(the.seed)
  nd = Node(t)
  leafs = list(nd.walk())
  at = {id(lf): k for k, lf in enumerate(leafs)}
  sorted_into = {id(r): k for k, lf in enumerate(leafs)
                 for r in lf.here.rows}
  def walk(row, root=None):
    "root=t measures against the ROOT clone, not each node's own"
    i = nd
    while i.lo:
      m = root or i.here
      i = i.lo if m.distx(row, i.a) <= m.distx(row, i.b) else i.hi
    return i
  local = sum(1 for r in t.rows if at[id(walk(r))] != sorted_into[id(r)])
  root = sum(1 for r in t.rows if at[id(walk(r, t))] != sorted_into[id(r)])
  # why: leaf() asks "nearer pole", which is exactly the MIDPOINT
  # cut x <= c/2; halve() cuts at the MEDIAN. See the README.
  srand(the.seed)                     # re-draw the ROOT split's poles
  fun, a, b = t.poles(some(t.rows, the.few))
  c = t.distx(a, b) + TINY
  xs = sorted(fun(r) for r in t.rows)
  med, mid = xs[len(xs) // 2], c / 2
  tween = sum(1 for x in xs if min(med, mid) < x <= max(med, mid))
  near = sum(1 for r in t.rows
             if (fun(r) <= mid) != (t.distx(r, a) <= t.distx(r, b)))
  print(say(dict(leafs=len(leafs), local=local, root=root)))
  print(say(dict(median=med, mid=mid))
        + f" rows between the two cuts: {tween}; midpoint!=nearer-pole: {near}")
  assert near == 0                    # nearer pole IS x <= c/2, exactly
  assert local > 0                    # leaf() does not invert halve()

def sides(t, few):
  "Which half each row landed in, for one --few setting."
  the.few = few
  srand(the.seed)
  a, b, lo, hi = t.halve(t.rows)
  return a, b, {id(r): 0 for r in lo} | {id(r): 1 for r in hi}

def test_few():
  "check 1: do the halves move when the sample shrinks?"
  t = Tbl(cells(the.file))
  keep = the.few
  _, _, base = sides(t, 128)          # the default is the yardstick
  for few in (8, 32, 128, 512):
    a, b, side = sides(t, few)
    n = len(side)
    same = sum(1 for k, v in side.items() if base[k] == v)
    # same_side near 0 is not a moved cut, it is the SAME cut with
    # lo/hi swapped, so score the partition both ways: see answer 1.
    print(say(dict(few=few, a=t.disty(a), b=t.disty(b)))
          + f" same_side={same}/{n} partition={max(same, n - same)}/{n}"
          + (" FLIPPED" if n - same > same else ""))
  the.few = keep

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
    except Exception as e: bad += 1; print(f"FAIL {k}: {e}")
  print(f"failures: {bad}")
  assert bad == 0

def sync():
  """Push shared settings into EVERY upstream module.

  In Lua `the` is one table reached through the _ENV chain, so
  all three files see one copy. In Python each module owns its
  globals, so a setting has to be pushed to whoever reads it:
  eg2.minkowski reads eg2.the.p, and eg1.say reads eg1.the.round.
  Miss one and the flag is silently ignored -- --round=4 printed
  2 decimals until this looped over eg1 as well as eg2.
  """
  for mod in (eg1, eg2):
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
