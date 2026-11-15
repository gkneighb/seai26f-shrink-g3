#!/usr/bin/env python3 -B
"""
eg4.py: cuts, trees, XAI. A port of ezr-eg4.lua.

USAGE: python3 eg4.py [--key=val ...] [test ...]

OPTIONS: (defaults below are parsed into `the`):
  --file   data file             = data/auto93.csv
  --seed   random seed           = 1234567891
  --round  decimals shown        = 2
  --p      minkowski coefficient = 2
  --leaf   tree: min rows in one leaf = 3
  --maxd   tree: max depth       = 4
  -h       print this help
"""
import os, sys; sys.dont_write_bytecode = True
from math import inf
from types import SimpleNamespace as o

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("eg0", "eg1", "eg2", "eg3"):
  sys.path.insert(0, os.path.join(HERE, "..", d))
from rand import srand
import eg1, eg2, eg3
from eg1 import Num, Sym, adds, say, thing, TINY
from eg2 import cells

UP, DOWN = "\u25b2", "\u25bc"          # lua spells these byte by byte

def settings(doc):
  import re
  pat = r"--(\w+)\s+[^=\n]*=\s*(\S+)"
  return o(**{k: thing(v) for k, v in re.findall(pat, doc)})

#--------------------------------------------------- discretize
# Good cuts: where splitting x most purifies some y summary.
# Every candidate feeds one `least` reducer, so no list of
# candidate cuts is ever built.

# lua: function least(    lo)
#        return function(x)
#          if x and (lo == nil or x[1] < lo[1]) then lo = x end
#          return lo end end
def least():
  """Min-so-far reducer: offer with f([val,..]), read with f().

  A visitor. The walker never learns what is collected, the
  collector never learns the walking order. O(1) memory over any
  number of candidates, and ties keep the FIRST one offered.
  """
  lo = None
  def f(x=None):
    nonlocal lo
    if x and (lo is None or x[0] < lo[0]): lo = x
    return lo
  return f

# lua: function val(a,b)
#        return (a:div()*a.n + b:div()*b.n)
#               / (a.n + b.n + TINY) end
def val(a, b):
  """Score a cut: the expected diversity of its two sides.

  Size-weighted, because a random row lands in a with
  probability a.n/n. Lower is better: both sides have made up
  their minds. Never asks whether y is a Num or a Sym, so the
  same tree does regression, classification or disty.
  """
  return (a.div()*a.n + b.div()*b.n) / (a.n + b.n + TINY)

# lua: function big(lo,n)
#        return the.leaf <= lo and lo <= n - the.leaf end
def big(lo, n):
  "True when both sides of a cut keep at least the.leaf rows."
  return the.leaf <= lo <= n - the.leaf

# lua: function SYM.cuts(c,xy,tot,acc,best,    d,b)
#        d = {}
#        for _,p in ipairs(xy) do
#          b = d[p[1]] or acc()
#          b:add(p[2]); d[p[1]] = b end
#        if #keys(d) > 1 then
#          for k,v in pairs(d) do
#            if big(v.n, #xy) then
#              best{val(v, tot - v), c.at, k} end end end end
def sym_cuts(c, xy, tot, acc, best):
  "One cut per symbol: x == k against everything else."
  d = {}
  for x, y in xy:
    d.setdefault(x, acc()).add(y)
  if len(d) > 1:
    for k, v in d.items():
      if big(v.n, len(xy)):
        best([val(v, tot - v), c.at, k])

# lua: function NUM.cuts(c,xy,tot,acc,best,    here)
#        table.sort(xy, function(a,b) return a[1] < b[1] end)
#        here = acc()
#        for j,p in ipairs(xy) do
#          here:add(p[2])
#          if j < #xy and p[1] ~= xy[j+1][1] and big(j,#xy) then
#            best{val(here, tot - here),c.at,p[1]} end end end
def num_cuts(c, xy, tot, acc, best):
  """Every cut of a sorted column, scored in ONE pass.

  The left summary grows a row at a time; the right side is
  never built, it is `tot - here` by week 1's subtraction
  algebra. O(n), not the obvious O(n*n) -- and it works only
  because `here` is a PREFIX of the sort. See answer 1.
  """
  xy.sort(key=lambda p: p[0])
  here = acc()
  for j, p in enumerate(xy, 1):       # lua is 1-based; j is a count
    here.add(p[1])
    if j < len(xy) and p[0] != xy[j][0] and big(j, len(xy)):
      best([val(here, tot - here), c.at, p[0]])

# the Lua writes `function NUM.cuts(..)` straight into the NUM
# table it built earlier, so the column protocol gains a verb
# after the fact. Same move here: attach, do not subclass, since
# Cols builds eg1.Num/eg1.Sym directly and nothing below should
# have to ask which kind of column it holds.
Num.cuts, Sym.cuts = num_cuts, sym_cuts

#-------------------------------------------------------- table
class Tbl(eg3.Tbl):
  """Week 3's table, plus the three verbs a tree needs.

  `clone` arrives from eg3, and `distx`/`disty`/`Y`/`Cols` from
  eg2, so none of it can drift.
  """

  # lua: function TBL.cuts(i,rows,c,Y,acc,best,    xy,tot)
  #        xy = {}
  #        for _,r in ipairs(rows) do
  #          if r[c.at] ~= "?" then
  #            push(xy, {r[c.at], Y(r)}) end end
  #        tot = adds(map(xy, 2), acc())
  #        c:cuts(xy, tot, acc, best) end
  def cuts(i, rows, c, Y, acc, best):
    "Feed one column's splits to `best`, skipping '?' cells."
    xy = [[r[c.at], Y(r)] for r in rows if r[c.at] != "?"]
    tot = adds([p[1] for p in xy], acc())
    c.cuts(xy, tot, acc, best)

  # lua: function TBL.bestcut(i,rows,Y,acc,best)
  #        for _,c in ipairs(i.cols.x) do
  #          i:cuts(rows,c,Y,acc,best) end
  #        return best() end
  def bestcut(i, rows, Y, acc, best):
    "Champion cut over every x column, as [val, at, v]."
    for c in i.cols.x: i.cuts(rows, c, Y, acc, best)
    return best()

  # lua: function TBL.divide(i,rows,c,v,    yes,no)
  #        yes, no = {}, {}
  #        for _,r in ipairs(rows) do
  #          push(c:holds(r[c.at], v) and yes or no, r) end
  #        return yes, no end
  def divide(i, rows, c, v):
    "Rows that hold c<=v (or c==v), and rows that do not."
    yes, no = [], []
    for r in rows:
      (yes if c.holds(r[c.at], v) else no).append(r)
    return yes, no

#-------------------------------------------------------- trees
def node(**kw):
  """A bare Tree, assembled rather than grown.

  Lua's `new(TREE,{..})` builds nodes two ways: recursively by
  Tree(), and field by field in leafed()/walk(). A class has
  one __init__, so that is the grower and this is the other.
  """
  t = Tree.__new__(Tree)
  t.at = t.v = t.yes = t.no = None
  vars(t).update(kw)
  return t

class Tree:
  """Take the champion cut, split yes/no, recurse.

  Y defaults to disty, so this is multi-objective optimization;
  hand it any Y and any accumulator and the same dozen lines do
  classification or regression instead.
  """

  # lua: function Tree(tbl,rows,Y,acc,    recurse)
  #        function recurse(rows,lvl,    ys,t,b,c,yes,no)
  #          ys = adds(map(rows, Y), acc())
  #          t  = new(TREE, {at=nil, v=nil, mu=ys:mid(), leafs=1,
  #                          here = tbl:clone(rows),
  #                          loss = ys.has and ys:div()
  #                                         or ys:mid()})
  #          t.val = t.loss
  #          if #rows >= 2*the.leaf and lvl < the.maxd then
  #            b = tbl:bestcut(rows, Y, acc, least())
  #            if b then
  #              c = tbl.cols.all[b[2]]
  #              yes, no = tbl:divide(rows, c, b[3])
  #              if #yes > 0 and #no > 0 then
  #                t.at, t.v = b[2], b[3]
  #                t.yes   = recurse(yes, lvl+1)
  #                t.no    = recurse(no,  lvl+1)
  #                t.val   = min(t.yes.val, t.no.val)
  #                t.leafs = t.yes.leafs + t.no.leafs end end end
  #          return t end
  #        Y = Y or tbl:Y(); acc = acc or Num
  #        return recurse(rows, 0) end
  def __init__(i, tbl, rows, Y=None, acc=None, lvl=0):
    Y = Y or tbl.Y()
    acc = acc or Num
    ys = adds([Y(r) for r in rows], acc())
    i.at = i.v = i.yes = i.no = None
    i.mu, i.leafs, i.here = ys.mid(), 1, tbl.clone(rows)
    # a Sym scores itself by entropy, a Num by its mean gap
    i.loss = ys.div() if hasattr(ys, "has") else ys.mid()
    i.val = i.loss
    if len(rows) >= 2*the.leaf and lvl < the.maxd:
      b = tbl.bestcut(rows, Y, acc, least())
      if b:
        c = tbl.cols.all[b[1]]
        yes, no = tbl.divide(rows, c, b[2])
        if yes and no:
          i.at, i.v = b[1], b[2]
          i.yes = Tree(tbl, yes, Y, acc, lvl+1)
          i.no = Tree(tbl, no, Y, acc, lvl+1)
          i.val = min(i.yes.val, i.no.val)
          i.leafs = i.yes.leafs + i.no.leafs

  # lua: function TREE.leafed(x)
  #        return new(TREE, {at=nil, mu=x.mu, loss=x.loss,
  #                     val=x.loss, leafs=1, here=x.here}) end
  def leafed(x):
    "This subtree, collapsed to one leaf."
    return node(mu=x.mu, loss=x.loss, val=x.loss,
                leafs=1, here=x.here)

  # lua: function TREE.walk(t,fun)
  #        if t.at == nil then return fun(t) end
  #        t.yes:sides(function(yes)
  #          t.no:sides(function(no)
  #            fun(new(TREE, {at=t.at, v=t.v, here=t.here,
  #                    yes=yes, no=no, val=min(yes.val,no.val),
  #                    leafs=yes.leafs+no.leafs})) end) end) end
  def walk(t):
    "Every pruning of this tree: each yes-pruning x each no-one."
    if t.at is None:
      yield t
      return
    for yes in t.yes.sides():
      for no in t.no.sides():
        yield node(at=t.at, v=t.v, here=t.here, yes=yes, no=no,
                   val=min(yes.val, no.val),
                   leafs=yes.leafs + no.leafs)

  # lua: function TREE.sides(t,fun)
  #        fun(t:leafed())
  #        if t.at ~= nil then t:walk(fun) end end
  def sides(t):
    "This tree as one leaf, then all of its prunings."
    yield t.leafed()
    if t.at is not None: yield from t.walk()

  # lua: function TREE.leaf(t,tbl,row,    c)
  #        while t.at do
  #          c = tbl.cols.all[t.at]
  #          t = c:holds(row[t.at], t.v) and t.yes or t.no end
  #        return t.mu end
  def leaf(t, tbl, row):
    "Walk a row to its leaf; that leaf's mean is the guess."
    while t.at is not None:
      c = tbl.cols.all[t.at]
      t = t.yes if c.holds(row[t.at], t.v) else t.no
    return t.mu

#--------------------------------------------- check your port
# 1. Sorting is what makes `here` the yes-side of a cut: the
#    rows with the smallest x ARE the rows with x <= v. Skip
#    the sort and `here` is just the first j rows in FILE
#    order, so "tot - here" still subtracts correctly but now
#    names a split that no test on x can produce -- while the
#    threshold attached to it builds a different split
#    entirely. Nothing crashes, and `least` keeps the LOWEST
#    claim, true or not, so a flattered cut wins. See test_sorted.
# 2. The floor on leaf size drops from 3 rows to 1, but at the
#    default --maxd=4 almost nothing follows: 14 leafs become
#    15 with one singleton, because depth, not the.leaf, stops
#    this tree. Lift the cap and it bites -- at --maxd=8, 71
#    leafs become 115 with 58 holding one row. That is
#    memorization: a one-row leaf has div() = 0, so val() reads
#    it as perfectly decided and the search is pulled toward
#    it, but its mu is one car's disty copied, not an estimate
#    -- a lookup entry, not a rule. See test_leaf1.
# 3. val is the MIN over the leaves, not an average, so pruning
#    changes it only if you cut the branch holding the best
#    leaf; every other branch collapses for free. 80 of the 256
#    prunings still score val 0.17, and the smallest needs 5
#    leafs instead of 14. Prefer that one: same claim, shorter
#    to read, so the model stays arguable. It keeps only the
#    path to the best leaf and folds every side subtree, big
#    (176 rows) or small, into one leaf. See test_prune.
# 4. Line 1 is the header, which is where you learn what better
#    even means: Lbs- is minimized, Acc+ and Mpg+ maximized.
#    Line 2 is the baseline to beat -- all 398 cars, d2h 0.53,
#    2970 lbs / 15.6 acc / 23.8 mpg. Line 3 is the better half,
#    since siblings print best-first, so the single most useful
#    test in the data is named right there: Volume <= 262 takes
#    299 cars to d2h 0.42 and 26.9 mpg. Ten seconds buys the
#    goals, the baseline, and the one question worth asking.
#    See test_top3.

#---------------------------------------------------- tree show
# ezr.lua keeps the printer in its own section, after the trees.
# Same split here, and for the same reason the Lua can do it:
# these are methods added to TREE after the fact. One row per
# node -- n, d2h, then each goal's mean under its own header.

# lua: function TREE.leaves(t,fun)
#        if t.at then t.yes:leaves(fun); t.no:leaves(fun)
#        else fun(t) end end
def leaves(t):
  "Every leaf below here, left to right."
  if t.at is not None:
    yield from t.yes.leaves()
    yield from t.no.leaves()
  else:
    yield t

# lua: function TREE.gstr(t)
#        return table.concat(map(t.here.cols.y, function(g)
#          return ("%9s"):format(show(g:mid())) end)) end
def gstr(t):
  "This node's goal means, as aligned columns."
  return "".join(f"{say(g.mid()):>9}" for g in t.here.cols.y)

# lua: function TREE.show(t,tbl,    lo,hi,recurse) ... end
def show(t, tbl):
  """Print the tree: one row per node, one column per goal.

  Siblings print lower mu first, so the best branch is always the
  one above, and the best and worst leaves are marked. That
  ordering is the whole XAI claim: ten seconds at the top of the
  page is the way to heaven.
  """
  def recurse(t, pre, txt):
    m = (UP if t.at is None and t.mu == lo else
         DOWN if t.at is None and t.mu == hi else " ")
    print(f"{m}{len(t.here.rows):4d} {t.mu:5.2f}"
          f"{t.gstr()}  {pre}{txt}")
    if t.at is not None:
      c = tbl.cols.all[t.at]
      label = lambda op: c.name + op + say(t.v)
      pre = pre + ("" if txt == "" else "|  ")
      a = [t.yes, " == " if hasattr(c, "has") else " <= "]
      b = [t.no, " ~= " if hasattr(c, "has") else " >  "]
      if b[0].mu < a[0].mu: a, b = b, a       # best branch first
      recurse(a[0], pre, label(a[1]))
      recurse(b[0], pre, label(b[1]))
  mus = [l.mu for l in t.leaves()]
  lo, hi = min(mus, default=inf), max(mus, default=-inf)
  print(f"{'n':>5} {'d2h':>5}"
        + "".join(f"{g.name:>9}" for g in t.here.cols.y))
  recurse(t, "", "")

Tree.leaves, Tree.gstr, Tree.show = leaves, gstr, show

#------------------------------------------------------- demos
def test_cuts():
  "the champion cut, named"
  t = Tbl(cells(the.file))
  b = t.bestcut(t.rows, t.Y(), Num, least())
  c = t.cols.all[b[1]]
  print(f"best cut: {c.name} <= {b[2]} (val {b[0]:.3f})")
  assert b[0] >= 0 and c

def test_show():
  "print the tree; goal means per node"
  t = Tbl(cells(the.file))
  tr = Tree(t, t.rows)
  tr.show(t)
  assert tr.leafs > 1

def test_tree():
  "visit every pruning; keep the best"
  t = Tbl(cells(the.file))
  tr = Tree(t, t.rows)
  n, best = 0, None
  for w in tr.walk():
    n += 1
    if (not best or w.val < best.val or
        (w.val == best.val and w.leafs < best.leafs)):
      best = w
  print(f"tree: {tr.leafs} leafs. prunings: {n}. "
        f"best: {best.leafs} leafs, val {say(best.val)}")
  assert best.val <= tr.val and best.leafs <= tr.leafs

def test_why():
  "one row's path to its leaf, in words"
  t = Tbl(cells(the.file))
  tr = Tree(t, t.rows)
  rows = sorted(t.rows, key=t.Y())
  def why(row):
    w, n = tr, 0
    while w.at is not None:
      c = t.cols.all[w.at]
      ok = c.holds(row[w.at], w.v)
      op = ((" == " if ok else " ~= ") if hasattr(c, "has")
            else (" <= " if ok else " >  "))
      sys.stdout.write(f"{c.name}{op}{say(w.v)}; ")
      w, n = (w.yes if ok else w.no), n + 1
    print("=> guess " + say(w.mu))
    return n, w.mu
  sys.stdout.write("best  row: "); n1, _ = why(rows[0])
  sys.stdout.write("worst row: "); n2, _ = why(rows[-1])
  assert n1 <= the.maxd and n2 <= the.maxd

def cutpass(t, Y, c, sort):
  "One column's one-pass cuts, with the sort optional."
  out = []
  xy = [[r[c.at], Y(r)] for r in t.rows if r[c.at] != "?"]
  if sort: xy.sort(key=lambda p: p[0])
  tot, here = adds([p[1] for p in xy], Num()), Num()
  for j, p in enumerate(xy, 1):
    here.add(p[1])
    if j < len(xy) and p[0] != xy[j][0] and big(j, len(xy)):
      out.append([val(here, tot - here), c.at, p[0]])
  return out

def test_sorted():
  """check 1: what the unsorted one-pass cuts actually score"""
  t = Tbl(cells(the.file))
  Y = t.Y()
  def honest(at, v):
    "re-score one cut by building BOTH sides from scratch"
    c, lo, hi = t.cols.all[at], Num(), Num()
    for r in t.rows:
      (lo if c.holds(r[at], v) else hi).add(Y(r))
    return val(lo, hi)
  out = {}
  for sort in (True, False):
    best = least()
    for c in t.cols.x:
      for cut in cutpass(t, Y, c, sort): best(cut)
    b = out[sort] = best()
    print(say(dict(sorted=sort))
          + f" champion {t.cols.all[b[1]].name} <= {b[2]}:"
          f" claims {b[0]:.4f}, honestly {honest(b[1], b[2]):.4f}")
  vol = [c for c in t.cols.x if c.name == "Volume"][0]
  for sort in (True, False):
    cuts = [c[2] for c in cutpass(t, Y, vol, sort)]
    print(say(dict(sorted=sort)) + f" Volume offered {len(cuts)} cuts"
          f" at {len(set(cuts))} distinct thresholds")
  a, z = out[True], out[False]
  assert a[1:] != z[1:]                      # a different cut wins
  assert abs(honest(*a[1:]) - a[0]) < 1e-9   # sorted: the claim is true
  assert abs(honest(*z[1:]) - z[0]) > 1e-3   # unsorted: it is not
  assert z[0] < a[0] < honest(*z[1:])        # and the lie looks BETTER

def test_leaf1():
  "check 2: --leaf=1 grows leafs of one row"
  t = Tbl(cells(the.file))
  keep = (the.leaf, the.maxd)
  for maxd in (4, 6, 8):
    for lf in (3, 1):
      the.leaf, the.maxd = lf, maxd
      sizes = sorted(len(l.here.rows)
                     for l in Tree(t, t.rows).leaves())
      print(say(dict(maxd=maxd, leaf=lf, leafs=len(sizes),
                     smallest=sizes[0], biggest=sizes[-1]))
            + f" singletons={sizes.count(1)}")
  the.leaf, the.maxd = keep
  # the depth cap, not the.leaf, is what stops the default tree
  the.leaf, the.maxd = 1, 8
  deep = sorted(len(l.here.rows) for l in Tree(t, t.rows).leaves())
  the.leaf, the.maxd = keep
  assert deep.count(1) > len(deep) / 3

def test_prune():
  "check 3: how many prunings score the same as the full tree"
  t = Tbl(cells(the.file))
  tr = Tree(t, t.rows)
  same = [w.leafs for w in tr.walk() if w.val == tr.val]
  print(say(dict(leafs=tr.leafs, val=tr.val, prunings=len(list(tr.walk())),
                 tied=len(same), smallest_tied=min(same))))
  assert min(same) < tr.leafs           # a smaller tree scores the same

def test_top3():
  "check 4: what ten seconds at the top of --show buys"
  t = Tbl(cells(the.file))
  tr = Tree(t, t.rows)
  best = tr.yes if tr.yes.mu <= tr.no.mu else tr.no
  kid = best.yes if best.yes.mu <= best.no.mu else best.no
  c = t.cols.all[tr.at]
  for lab, x in (("all", tr), ("best half", best), ("then", kid)):
    print(say(dict(rows=len(x.here.rows), d2h=x.mu))
          + "  " + say([g.mid() for g in x.here.cols.y]) + f"  {lab}")
  print(f"the one test worth knowing: {c.name} <= {say(tr.v)}")
  assert best.mu < tr.mu and kid.mu < best.mu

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
  "Push shared settings into every upstream module; see eg3."
  for mod in (eg1, eg2, eg3):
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
