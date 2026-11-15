"""ezr.py: multi-goal trees, explanation, active learning, optimization.

A Python port of ezr-verbose.lua (a long-hand rewrite of the course's
ezr.lua, (c) 2026 Tim Menzies, MIT license) and of the parts of
ezr-lib.lua it uses. Every class, function, method and field keeps the
name it has in ezr.lua. Given the same seed and the same data, this file
draws the same random numbers in the same order and returns the same
answers as the Lua.

Quick tour (everything below is importable):

    import ezr
    tbl  = ezr.Tbl(ezr.csv("data.csv"))    # rows + one summary per column
    tbl.cols.x, tbl.cols.y                 # input columns, goal columns
    tbl.disty(row)                         # distance to the ideal goals: 0 is best
    tbl.distx(row1, row2)                  # distance between two rows' inputs
    best_first = ezr.keysort(tbl.rows, tbl.Y())
    lo, hi, lo_half, hi_half = tbl.halve() # split rows along two far-apart poles
    root = ezr.Node(tbl)                   # recursive halving; root.leaf(row)
    labelled = tbl.acquirer(ezr.the.budget)  # find good rows, labelling few
    tree = ezr.Tree(tbl, labelled)         # decision tree on the best cuts
    tree.leaf(tbl, row); tree.show(tbl)    # its guess for a row; print it
    ezr.same(sorted(xs), sorted(ys))       # are two samples the same?
    ezr.ranks({"a": xs, "b": ys})          # rank treatments, ties share a rank

Differences from the Lua, all of them forced by Python:
  * Positions count from 0: a column's `at`, a row's cells, list indexes.
    (rand(n) still returns an int in 1..n, as in the Lua.)
  * A missing value is the string "?", as in the Lua.
  * csv(path) opens the path it is given; the Lua's search of a data
    folder, its command-line parser and its demo runner are not ported.
  * Where the Lua loops over a dictionary with `pairs` (order undefined),
    this file loops in insertion order.
  * `round` is called `rounded`, so Python's own `round` is not hidden.

Settings live in `the`, read from the options text below.
"""
import json as _json
import math
import os
import re as _re

HELP = """
core options:
  round=2          decimals printed by show
  seed=1234567891  every random stream starts here

inference options:
  budget=12    acquire: max labels
  cap=1024     holdout: max rows kept
  check=5      holdout: test rows labelled
  few=128      sample size for cheap guesses
  keepf=0.66   acquire: pool kept per cull
  leaf=3       tree: min rows in one leaf
  maxd=4       tree: max depth
  more=4       acquire: labels per round
  p=2          minkowski coefficient
  stop=32      min rows before a split halts"""

TINY = 1e-32          # added to denominators so nothing divides by zero
UP, DOWN = "▲", "▼"   # markers for the best and worst leaf when a tree is printed

# =============================================================================
# THE BATTERIES (from ezr-lib.lua)
# =============================================================================

def thing(s):
    """Text to a number, a boolean, or (failing those) the trimmed text itself.
    "3" -> 3, "3.5" -> 3.5, "True" -> True, "False" -> False, " x " -> "x"."""
    s = s.strip()
    if _re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if _re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", s):
        return float(s)
    if _re.fullmatch(r"[+-]?0[xX][0-9a-fA-F]+", s):
        return int(s, 16)
    if s == "True":
        return True
    if s == "False":
        return False
    return s


def csv(file):
    """Yield the rows of a csv file, one list of cells per line, each cell
    passed through thing(). The first row is the header. Blank lines are
    skipped, and anything after a "%" on a line is a comment."""
    with open(file, encoding="utf-8-sig") as f:      # utf-8-sig drops a leading byte-order mark
        for line in f:
            line = line.split("%")[0].strip()
            if line != "":
                yield [thing(cell) for cell in line.split(",")]


class The:
    """The settings: one attribute per `name=value` word that follows
    whitespace in a help text. The manual and the defaults are the same
    text, so they cannot disagree."""
    def __init__(self, text):
        for name, value in _re.findall(r"\s([A-Za-z]\w*)=(\S+)", " " + text):
            setattr(self, name, thing(value))


the = The(HELP)


def _override():
    """Change settings at run time without editing any script: JSON in the
    EZR_SETTINGS environment variable, else in ezr_settings.json beside this
    file. Only names already in `the` are taken."""
    text = os.environ.get("EZR_SETTINGS")
    if text is None:
        beside = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ezr_settings.json")
        text = open(beside).read() if os.path.exists(beside) else "{}"
    for name, value in _json.loads(text).items():
        if hasattr(the, name):
            setattr(the, name, value)


_override()


def keysort(items, key):
    """A sorted copy of `items`, ordered by key(item). Stable: items with
    equal keys keep the order they came in."""
    return sorted(items, key=key)


def least():
    """A "lowest so far" reducer. Call offer((score, ...)) to put a
    candidate forward; call offer() to read the champion (None if nothing
    was offered). On a tie the earlier candidate stays. No list of
    candidates is ever built."""
    champion = [None]
    def offer(candidate=None):
        if candidate is not None and (champion[0] is None or candidate[0] < champion[0][0]):
            champion[0] = candidate
        return champion[0]
    return offer


# --- randomness ---------------------------------------------------------------
# Our own Park-Miller generator, in exact integer arithmetic, so one seed
# gives the same stream here, in the Lua, and on any machine.

Seed = 1234567891     # the state of the one generator in this file


def srand(n=None):
    """Reseed with any integer; the state lands in 1..2^31-2."""
    global Seed
    Seed = math.floor(1234567891 if n is None else n) % 2147483647
    if Seed <= 0:
        Seed = Seed + 2147483646


def rand(lo=None, hi=None):
    """No arguments: a float in [0,1). One argument n: an int in 1..n.
    Two arguments: an int in lo..hi."""
    global Seed
    Seed = (16807 * Seed) % 2147483647
    x = Seed / 2147483647
    if lo is None:
        return x
    if hi is None:
        lo, hi = 1, lo
    return lo + math.floor(x * (hi - lo + 1))


def shuffle(items):
    """A shuffled copy (Fisher-Yates); the input list is left alone."""
    out = list(items)
    for at in range(len(out), 1, -1):          # at = n, n-1, ..., 2  (counting from 1)
        j = rand(at)
        out[at - 1], out[j - 1] = out[j - 1], out[at - 1]
    return out


def some(items, k):
    """k items at random, or all of them (shuffled) if k is too big."""
    return shuffle(items)[:max(0, min(k, len(items)))]


# --- rendering ----------------------------------------------------------------

def rounded(v, places=None):
    """Round to `places` decimals (default the.round). A whole result comes
    back as an int, so 15.0 prints as 15."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return v
    if v % 1 == 0:
        return math.floor(v)
    scale = 10 ** (the.round if places is None else places)
    v = math.floor(v * scale + 0.5) / scale
    return math.floor(v) if v % 1 == 0 else v


def show(x):
    """Render anything as text. Numbers are rounded; lists print as
    {a b c}; dictionaries and objects as {:key value ...} with the keys
    sorted, skipping any key that starts with "_"."""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, float)):
        r = rounded(x)
        return str(r) if isinstance(r, int) else ("%.14g" % r)
    if x is None:
        return "nil"
    if isinstance(x, (list, tuple)):
        return "{" + " ".join(show(v) for v in x) + "}"
    if isinstance(x, dict) or hasattr(x, "__dict__"):
        d = x if isinstance(x, dict) else vars(x)
        return "{" + " ".join(sorted(f":{k} {show(v)}" for k, v in d.items()
                                     if not str(k).startswith("_") and v is not None)) + "}"
    return str(x)


class _Shown:
    """Base class: printing an object prints its fields."""
    def __repr__(self):
        return show(self)


# =============================================================================
# COLUMNS
# =============================================================================
# Every column of a table is summarised by either a Num (numbers) or a Sym
# (symbols). The first letter of the column's name decides which:
#
#     lower-case first letter  ->  Sym   (e.g. "origin")
#     anything else            ->  Num   (e.g. "Weight")
#
# Both kinds answer the same five questions, so the rest of the code never
# needs to know which kind it is holding:
#
#     add(v)      remember one more value (or forget one)
#     mid()       the "middle" value (mean or mode)
#     div()       how spread out the values are (standard deviation or entropy)
#     norm(v)     map a value onto 0..1
#     dist(a,b)   how far apart two values are, on 0..1

def Col(name, at):
    """A Sym or a Num for the column called `name` at position `at`."""
    if "a" <= name[:1] <= "z":
        return Sym(name, at)
    return Num(name, at)


class Num(_Shown):
    """Summary of a numeric column.

    at      column position in a row (default 0)
    name    header text (default "")
    n       how many values have been seen
    mu      running mean
    m2      running sum of squared differences from the mean
            (Welford's algorithm; variance = m2 / (n - 1))
    heaven  the ideal value of this column after normalisation: 0 if the
            name ends in "-" (minimise it), 1 otherwise (maximise it)"""
    def __init__(self, name=None, at=None):
        self.name = name or ""
        self.at = at or 0
        self.n = 0
        self.mu = 0
        self.m2 = 0
        self.heaven = 0 if self.name.endswith("-") else 1

    def add(self, value, increment=None):
        """Update the running mean and spread in one pass. With increment
        -1 the same formula runs backwards and removes the value instead.
        Unknown values ("?") are ignored. Returns the value."""
        if value == "?":
            return value
        increment = 1 if increment is None else increment
        self.n = self.n + increment
        difference_from_old_mean = value - self.mu
        self.mu = self.mu + increment * difference_from_old_mean / self.n
        difference_from_new_mean = value - self.mu
        self.m2 = self.m2 + increment * difference_from_old_mean * difference_from_new_mean
        return value

    def mid(self):
        """The middle of a numeric column is its mean."""
        return self.mu

    def div(self):
        """Its spread: the sample standard deviation (0 below two values)."""
        if self.n < 2:
            return 0
        return math.sqrt(max(self.m2, 0) / (self.n - 1))

    def norm(self, value):
        """Where does `value` sit in this column, on 0..1? A z-score,
        clamped to -3..3, through a logistic curve that closely follows the
        normal distribution: roughly "the share of values below this one"."""
        if value == "?":
            return value
        z = (value - self.mu) / (self.div() + TINY)
        z = max(-3, min(3, z))
        return 1 / (1 + math.exp(-1.702 * z))

    def holds(self, cell, threshold):
        """Does this cell pass the test "cell <= threshold"? An unknown
        cell always passes, so a row with missing data is never dropped."""
        if cell == "?":
            return True
        return cell <= threshold

    def dist(self, a, b):
        """Gap between two numbers, on 0..1: normalise both, take the
        absolute difference. If one is unknown, assume the worst: put it at
        whichever end is furthest from the known one. Both unknown: 1."""
        if a == "?" and b == "?":
            return 1
        a = self.norm(a)
        b = self.norm(b)
        if a == "?":
            a = 0 if b > 0.5 else 1
        if b == "?":
            b = 0 if a > 0.5 else 1
        return abs(a - b)

    def __sub__(total, part):
        """total - part: a new Num summarising what is left when `part`
        (a subset of `total`) is removed. This is what lets one pass over
        sorted data score every split point: right = total - left."""
        rest_count = total.n - part.n
        if rest_count < 1:
            return Num(total.name, total.at)
        mean_gap = part.mu - total.mu
        rest = Num(total.name, total.at)
        rest.heaven = total.heaven
        rest.n = rest_count
        rest.mu = (total.n * total.mu - part.n * part.mu) / rest_count
        rest.m2 = max(0, total.m2 - part.m2 - mean_gap * mean_gap * total.n * part.n / rest_count)
        return rest

    def reset(self):
        """Back to an empty summary."""
        self.n, self.mu, self.m2 = 0, 0, 0

    def cuts(self, xy_pairs, total, make_summary, offer):
        """Offer every candidate cut "column <= v" of a numeric column: one
        for each boundary between different sorted x values that leaves
        both sides big enough. One pass: `left` summarises every y so far,
        and the right side is simply total - left.
            xy_pairs      list of [x value, y value]; sorted here, in place
            total         summary of all the y values
            make_summary  makes an empty y summary (e.g. Num)
            offer         a least() reducer; called as offer((score, at, value))"""
        xy_pairs.sort(key=lambda pair: pair[0])
        left = make_summary()
        for position, pair in enumerate(xy_pairs, 1):
            left.add(pair[1])
            if position < len(xy_pairs):
                x_here = pair[0]
                x_next = xy_pairs[position][0]
                if x_here != x_next and big(position, len(xy_pairs)):
                    right = total - left
                    offer((val(left, right), self.at, x_here))


class Sym(_Shown):
    """Summary of a symbolic column.

    at    column position in a row (default 0)
    name  header text (default "")
    n     how many values have been seen
    has   dictionary: each symbol -> how often it was seen"""
    def __init__(self, name=None, at=None):
        self.name = name or ""
        self.at = at or 0
        self.n = 0
        self.has = {}

    def add(self, value, increment=None):
        """Count one more of `value`; increment -1 forgets one instead.
        Unknown values ("?") are ignored. Returns the value."""
        if value == "?":
            return value
        increment = 1 if increment is None else increment
        self.n = self.n + increment
        self.has[value] = self.has.get(value, 0) + increment
        if self.has[value] <= 0:
            del self.has[value]
        return value

    def mid(self):
        """The middle of a symbolic column is its mode, the most common
        symbol (on a tie, the one seen first)."""
        highest, most_common = -1, None
        for symbol, count in self.has.items():
            if count > highest:
                highest, most_common = count, symbol
        return most_common

    def div(self):
        """Its spread: the entropy of the counts, in bits. 0 means every
        value is the same; bigger means more mixed."""
        entropy = 0
        for count in self.has.values():
            probability = count / self.n
            entropy = entropy + (-probability * math.log(probability) / math.log(2))
        return entropy

    def norm(self, value):
        """Symbols have no 0..1 scale, so they come back unchanged."""
        return value

    def holds(self, cell, symbol):
        """Does this cell pass the test "cell == symbol"? An unknown cell
        always passes."""
        if cell == "?":
            return True
        return cell == symbol

    def dist(self, a, b):
        """Two symbols are the same (0) or different (1). Both unknown: 1."""
        if a == "?" and b == "?":
            return 1
        return 1 if a != b else 0

    def __sub__(total, part):
        """total - part: a new Sym whose counts are total's minus part's
        (keeping only the positive ones)."""
        rest = Sym(total.name, total.at)
        for symbol, total_count in total.has.items():
            remaining = total_count - part.has.get(symbol, 0)
            if remaining > 0:
                rest.has[symbol] = remaining
                rest.n = rest.n + remaining
        return rest

    def reset(self):
        """Back to an empty summary."""
        self.n, self.has = 0, {}

    def cuts(self, xy_pairs, total, make_summary, offer):
        """Offer every candidate cut "column == symbol" of a symbolic
        column: one per symbol, against everything else. A column with one
        symbol offers nothing. Arguments as in Num.cuts."""
        y_summary_per_symbol = {}
        for symbol, y_value in xy_pairs:
            summary = y_summary_per_symbol.get(symbol) or make_summary()
            summary.add(y_value)
            y_summary_per_symbol[symbol] = summary
        if len(y_summary_per_symbol) <= 1:
            return
        for symbol, summary in y_summary_per_symbol.items():
            if big(summary.n, len(xy_pairs)):
                everything_else = total - summary
                offer((val(summary, everything_else), self.at, symbol))


# =============================================================================
# TABLES
# =============================================================================
# A Tbl holds a list of rows plus one column summary per column. The first
# row of any data source is the header. The header alone decides each
# column's kind (Num or Sym, see Col) and its role:
#
#     name ends in "!"         -> the class column           (cols.klass)
#     name ends in "+" or "-"  -> a goal to maximise or minimise  (cols.y)
#     name ends in "X"         -> ignored
#     anything else            -> an input column            (cols.x)
#
# Every column, whatever its role, is also in cols.all.

class Cols(_Shown):
    """The column summaries of a table, sorted into roles.

    names  the original header (so the table can be cloned later)
    all    every column summary, in position order
    x      the input columns
    y      the goal columns
    klass  the class column, if any"""
    def __init__(self, names):
        self.names = names
        self.all, self.x, self.y, self.klass = [], [], [], None
        for position, name in enumerate(names):
            column = Col(name, position)
            self.all.append(column)
            if name.endswith("!"):
                self.klass = column
            elif name.endswith("+") or name.endswith("-"):
                self.y.append(column)
            elif not name.endswith("X"):
                self.x.append(column)

    def add(self, row, increment=None):
        """Feed each cell of `row` to the summary of its column
        (increment -1 forgets the row instead). Returns the row."""
        for column in self.all:
            column.add(row[column.at], increment)
        return row


class Tbl(_Shown):
    """A table: rows plus their column summaries.

    rows   every data row, in the order added (each row is a list of cells)
    cols   the column summaries (a Cols)
    mid    cached centroid (see mids)
    model  optional function that labels rows on demand (see label)

    `source` is a list of rows, or anything that yields rows (such as
    csv(file)); its first row must be the header."""
    def __init__(self, source):
        rows = iter(source)
        self.rows = []
        self.mid = None
        self.model = None
        self.cols = Cols(next(rows))
        for row in rows:
            self.add(row)

    def add(self, row):
        """Store the row and update every column summary."""
        self.cols.add(row)
        self.rows.append(row)
        self.mid = None
        return row

    def clone(self, rows=None):
        """A new table with the same header and fresh summaries, filled
        with `rows` if given. It shares this table's model, so rows in the
        clone can still be labelled."""
        fresh = Tbl([self.cols.names])
        for row in rows or []:
            fresh.add(row)
        fresh.model = self.model
        return fresh

    def mids(self):
        """The centroid: the middle (mean or mode) of every column.
        Computed once and cached until the rows change."""
        if self.mid is None:
            self.mid = [column.mid() for column in self.cols.all]
        return self.mid

    def sub(self, row):
        """Forget a row: un-count it from every column and take it out of
        the row list (the same row object, not merely an equal one). If
        that empties the table, every column is reset, so rounding error
        left by many adds and subtracts cannot linger."""
        self.cols.add(row, -1)
        self.mid = None
        for position, stored in enumerate(self.rows):
            if stored is row:
                del self.rows[position]
                break
        if len(self.rows) == 0:
            for column in self.cols.all:
                column.reset()
        return row

    # --- distance -------------------------------------------------------------
    # Turn "how different are these two rows?" into one number in 0..1.
    #   distx  measures two rows by their INPUT columns (what they look like).
    #   disty  measures one row by its GOAL columns: how far is it from
    #          "heaven", the ideal value of every goal? 0 is perfect.

    def distx(self, row1, row2):
        """Distance between two rows, using only the input columns."""
        return minkowski(self.cols.x, lambda column: column.dist(row1[column.at], row2[column.at]))

    def label(self, row):
        """Fill in the goal values of an unlabelled row by asking this
        table's model: model(x_values, how_many_goals) -> one value per
        goal. Each value is written into the row and added to that goal
        column's summary. Returns the row.

        This is the hook for an outside oracle: replace it, or set
        tbl.model, to make an unseen row run something."""
        x_values = [row[column.at] for column in self.cols.x]
        goal_values = self.model(x_values, len(self.cols.y))
        for goal_index, goal_column in enumerate(self.cols.y):
            row[goal_column.at] = goal_column.add(goal_values[goal_index])
        return row

    def disty(self, row):
        """Distance to heaven: how far this row's goals are from ideal, on
        0..1 (0 is the best possible row). Each goal is normalised and
        compared with its heaven (0 to minimise, 1 to maximise).

        If the table has a model and the row's goals are still "?", the
        row is labelled right here, so disty on a new row costs one label."""
        first_goal = self.cols.y[0]
        if self.model and row[first_goal.at] == "?":
            self.label(row)
        return minkowski(self.cols.y,
                         lambda goal: abs(goal.norm(row[goal.at]) - goal.heaven))

    def Y(self):
        """disty as a stand-alone function, handy for sorting:
        keysort(rows, tbl.Y()) sorts rows best first."""
        return lambda row: self.disty(row)

    # --- clusters ---------------------------------------------------------------
    # Split rows in half, over and over, using two far-apart "poles":
    #   1. Pick a random row; the row furthest from it is lo.
    #   2. The row furthest from lo is hi.
    #   3. lo and hi are roughly the two ends of the data's longest axis.
    #      Place every row on the line between them and sort.
    #   4. The first half of that sort is the "lo" half.
    # It needs only distances between rows, so it is cheap enough to run on
    # data nobody has labelled yet.

    def poles(self, rows, lo=None, hi=None):
        """Choose two far-apart rows (unless given), make lo the BETTER of
        the two (smaller disty), and return (project, lo, hi), where
        project(row) places a row on the lo..hi line: small values are near
        lo, the good pole. (By the cosine rule, with a = dist(lo,row),
        b = dist(hi,row), c = dist(lo,hi): position = (a^2 + c^2 - b^2) / 2c.)
        Comparing lo and hi calls disty, which may label them."""
        def furthest_from(anchor):
            return keysort(rows, lambda other: self.distx(other, anchor))[-1]

        if lo is None:
            random_row = rows[rand(len(rows)) - 1]
            lo = furthest_from(random_row)
        if hi is None:
            hi = furthest_from(lo)
        if self.disty(lo) > self.disty(hi):
            lo, hi = hi, lo
        pole_gap = self.distx(lo, hi) + TINY

        def project(row):
            to_lo = self.distx(lo, row)
            to_hi = self.distx(hi, row)
            return (to_lo ** 2 + pole_gap * pole_gap - to_hi ** 2) / (2 * pole_gap)

        return project, lo, hi

    def halve(self, rows=None):
        """Split rows into two halves along the poles; returns
        (lo, hi, lo_half, hi_half). The poles come from a random sample of
        the.few rows, to keep the cost down on big tables. The first half
        is the one nearer the better pole."""
        rows = rows or self.rows
        sample = some(rows, the.few)
        project, lo, hi = self.poles(sample)
        sorted_rows = keysort(rows, project)
        middle = len(sorted_rows) // 2
        return lo, hi, sorted_rows[:middle], sorted_rows[middle:]

    # --- acquire (active learning) ----------------------------------------------
    # Labelling a row (finding its goal values) is assumed to be expensive,
    # so we want to find good rows while labelling as few as possible.
    #   1. Label a few rows from the current pool.
    #   2. Use the labelled rows to find a good pole and a bad pole.
    #   3. Keep only the part of the pool nearest the good pole (the fraction
    #      the.keepf), throwing the rest away unlabelled.
    #   4. Repeat until the budget is spent or the pool is too small.

    def acquire(self, pool, budget, labelled, lo=None, hi=None):
        """One sweep of the loop above. Returns `labelled`.
            pool      the candidate rows for this sweep
            budget    the most rows we may ever label, in total
            labelled  rows already labelled (this list is appended to)
            lo, hi    optional fixed poles, from an earlier sweep"""
        already_labelled = {id(row) for row in labelled}
        while len(pool) >= 2 * the.leaf:
            labels_left_this_round = min(the.more, budget - len(labelled))
            labelled_in_pool = []        # labelled rows in this pool, old and new
            for row in pool:
                if id(row) in already_labelled:
                    labelled_in_pool.append(row)
                elif labels_left_this_round > 0:
                    labels_left_this_round = labels_left_this_round - 1
                    already_labelled.add(id(row))
                    labelled.append(row)
                    labelled_in_pool.append(row)
            if len(labelled) >= budget:
                return labelled          # budget spent: stop
            project, _, _ = self.poles(labelled_in_pool, lo, hi)
            sorted_pool = keysort(pool, project)
            keep_count = max(1, math.floor(the.keepf * len(pool)))
            pool = sorted_pool[:keep_count]
        return labelled

    def acquirer(self, budget):
        """Run sweeps of acquire until the budget is spent, every row is
        labelled, or a sweep labelled nothing new. After each sweep the
        best and worst labelled rows become the fixed poles for the next.
        Returns the labelled rows, best first."""
        labelled = []
        lo, hi = None, None
        while True:
            count_before = len(labelled)
            labelled = self.acquire(shuffle(self.rows), budget, labelled, lo, hi)
            if len(labelled) >= budget or len(labelled) >= len(self.rows) or len(labelled) == count_before:
                break
            best_first = keysort(labelled, self.Y())
            lo, hi = best_first[0], best_first[-1]
        return keysort(labelled, self.Y())

    # --- finding good cuts --------------------------------------------------------
    # A "cut" is a test on one input column, like "Weight <= 3000" or
    # "origin == 2". It splits rows into two groups. A good cut makes each
    # group pure in some score y (such as disty): low spread inside each
    # group. Candidates are tuples (score, column position, value), handed
    # to a least() reducer that remembers only the lowest-scoring one.

    def cuts(self, rows, column, Y, make_summary, offer):
        """Offer every candidate cut of one column. Rows whose cell in
        this column is unknown are skipped. Y(row) is the score we want
        each side to be pure in."""
        xy_pairs = [[row[column.at], Y(row)] for row in rows if row[column.at] != "?"]
        total = make_summary()
        for pair in xy_pairs:
            total.add(pair[1])
        column.cuts(xy_pairs, total, make_summary, offer)

    def bestcut(self, rows, Y, make_summary, offer):
        """Offer the cuts of every input column, then return the winner
        (score, at, value), or None if no cut qualified."""
        for column in self.cols.x:
            self.cuts(rows, column, Y, make_summary, offer)
        return offer()

    def divide(self, rows, column, value):
        """Apply the test "column <= value" (Num) or "column == value"
        (Sym). Returns (yes_rows, no_rows)."""
        yes_rows, no_rows = [], []
        for row in rows:
            (yes_rows if column.holds(row[column.at], value) else no_rows).append(row)
        return yes_rows, no_rows

    # --- scoring ------------------------------------------------------------------
    # How good was an answer, honestly?

    def wins(self, rows=None):
        """Build a grader. For a row it reports what percent of the gap
        between the pool's MEDIAN row and its BEST row was closed: 100 is
        as good as the best row, 0 no better than the median, negative is
        worse than the median (clamped at -100)."""
        scores = sorted(self.disty(row) for row in (rows or self.rows))
        best = scores[0]
        median = scores[len(scores) // 2]

        def grade(row):
            percent = 100 * (1 - (self.disty(row) - best) / (median - best + TINY))
            return max(-100, min(100, percent))
        return grade

    def holdout(self, method=None):
        """An honest test of a labelling method:
          1. Shuffle, and split the rows into a train half and a test half.
          2. Let `method` label rows from the train half, spending at most
             the.budget - the.check labels (default method: acquirer).
          3. Grow a tree from those labelled rows.
          4. Use the tree to rank the UNSEEN test rows; label only the top
             the.check of them (these labels count against the budget).
          5. Return the best of those checked rows."""
        method = method or (lambda train_tbl, budget: train_tbl.acquirer(budget))
        shuffled_rows = shuffle(self.rows)
        half = len(shuffled_rows) // 2
        train_rows, test_rows = shuffled_rows[:half], shuffled_rows[half:]
        labelled = method(self.clone(train_rows), the.budget - the.check)
        assert len(labelled) + the.check <= the.budget      # total spend stays in budget
        tree = Tree(self, labelled)
        ranked_test = keysort(test_rows, lambda row: tree.leaf(self, row))
        top_few = ranked_test[:the.check]
        return keysort(top_few, self.Y())[0]


def adds(source=None, summary=None):
    """Feed every value from a list (or anything iterable) into a summary
    and return it. With no summary a new Num is used, so adds([1, 2, 3]) is
    a quick way to get the mean and spread of some numbers."""
    summary = summary or Num()
    for value in source or []:
        summary.add(value)
    return summary


def minkowski(columns, gap_function):
    """Combine per-column gaps into one distance on 0..1:
    ((sum of gap^p) / number of columns) ^ (1/p), with p = the.p
    (2 is Euclidean, 1 is Manhattan)."""
    total_of_powers = 0
    count = TINY
    for column in columns:
        count = count + 1
        total_of_powers = total_of_powers + gap_function(column) ** the.p
    return (total_of_powers / count) ** (1 / the.p)


def val(a, b):
    """Expected spread after a split into summaries a and b:
    (div(a)*n(a) + div(b)*n(b)) / (n(a) + n(b)). Lower is better."""
    return (a.div() * a.n + b.div() * b.n) / (a.n + b.n + TINY)


def big(left_count, total):
    """True when both sides of a cut hold at least the.leaf rows."""
    return the.leaf <= left_count and left_count <= total - the.leaf


# =============================================================================
# CLUSTER TREE
# =============================================================================

class Node(_Shown):
    """One node of a binary tree built by halving recursively, until a node
    has fewer than 2 * the.stop rows.

    here   a Tbl holding just this node's rows
    a, b   the two poles used to split this node (if it was split)
    lo     child node with the half nearer pole a (None at a leaf)
    hi     child node with the half nearer pole b (None at a leaf)"""
    def __init__(self, tbl, rows=None):
        rows = rows or tbl.rows
        self.here = tbl.clone(rows)
        self.a = self.b = self.lo = self.hi = None
        if len(rows) >= 2 * the.stop:
            self.a, self.b, lo_half, hi_half = tbl.halve(rows)
            if len(lo_half) > 0 and len(hi_half) > 0:
                self.lo = Node(tbl, lo_half)
                self.hi = Node(tbl, hi_half)

    def leaf(self, row):
        """Drop a row down the tree to a leaf: at each level go to
        whichever child's pole (a or b) is nearer to the row."""
        node = self
        while node.lo:
            tbl = node.here
            node = node.lo if tbl.distx(row, node.a) <= tbl.distx(row, node.b) else node.hi
        return node


# =============================================================================
# DECISION TREE
# =============================================================================
# Split on the best cut, then split each side on ITS best cut, and so on,
# down to depth the.maxd. Also here: walk and sides, which visit every
# PRUNING of a grown tree (every smaller tree you get by turning subtrees
# into leaves).

class Tree(_Shown):
    """One node of a decision tree.

    at     position of the column tested here (None at a leaf)
    v      the value tested against (None at a leaf)
    yes    subtree for rows that pass the test
    no     subtree for rows that fail the test
    mu     the middle y value of this node's rows (the leaf's guess)
    loss   the spread of this node's y values (entropy) when y is symbolic;
           their mean when y is numeric (with Y = disty, a lower mean is a
           better node)
    val    the best (lowest) loss of any leaf at or below this node
    leafs  how many leaves are at or below this node
    here   a Tbl of just this node's rows

    Tree(tbl, rows) grows the tree. Y(row) is the score to predict
    (default tbl.Y(), that is disty); make_summary makes an empty summary
    of Y values (default Num)."""
    def __init__(self, tbl, rows, Y=None, make_summary=None, depth=0):
        Y = Y or tbl.Y()
        make_summary = make_summary or Num
        y_summary = make_summary()
        for row in rows:
            y_summary.add(Y(row))
        self.at = self.v = self.yes = self.no = None
        self.mu = y_summary.mid()
        self.leafs = 1
        self.here = tbl.clone(rows)
        self.loss = y_summary.div() if isinstance(y_summary, Sym) else y_summary.mid()
        self.val = self.loss
        if len(rows) >= 2 * the.leaf and depth < the.maxd:
            best = tbl.bestcut(rows, Y, make_summary, least())
            if best:
                _, column_position, cut_value = best
                column = tbl.cols.all[column_position]
                yes_rows, no_rows = tbl.divide(rows, column, cut_value)
                if len(yes_rows) > 0 and len(no_rows) > 0:
                    self.at = column_position
                    self.v = cut_value
                    self.yes = Tree(tbl, yes_rows, Y, make_summary, depth + 1)
                    self.no = Tree(tbl, no_rows, Y, make_summary, depth + 1)
                    self.val = min(self.yes.val, self.no.val)
                    self.leafs = self.yes.leafs + self.no.leafs

    @staticmethod
    def _made(**fields):
        """A Tree node built straight from its fields, without growing."""
        node = object.__new__(Tree)
        node.at = node.v = node.yes = node.no = node.mu = node.loss = None
        vars(node).update(fields)
        return node

    def leafed(self):
        """A copy of this node with its subtrees cut off: a single leaf."""
        return Tree._made(mu=self.mu, loss=self.loss, val=self.loss, leafs=1, here=self.here)

    def walk(self, visit):
        """Call visit(pruned_tree) for every pruning of this tree. A leaf
        has one pruning: itself. An internal node's prunings are every
        combination of (a pruning of yes) with (a pruning of no), where
        each side may also be collapsed to a single leaf (see sides)."""
        if self.at is None:
            return visit(self)

        def with_yes(yes_version):
            def with_no(no_version):
                visit(Tree._made(at=self.at, v=self.v, here=self.here, yes=yes_version, no=no_version,
                                 val=min(yes_version.val, no_version.val),
                                 leafs=yes_version.leafs + no_version.leafs))
            self.no.sides(with_no)
        self.yes.sides(with_yes)

    def sides(self, visit):
        """Call visit on this node collapsed to one leaf, then on every
        pruning of the node as it is."""
        visit(self.leafed())
        if self.at is not None:
            self.walk(visit)

    def leaf(self, tbl, row):
        """Walk a row down the tree, following each test, and return the
        mu of the leaf it lands in: the tree's guess for that row."""
        node = self
        while node.at is not None:
            column = tbl.cols.all[node.at]
            node = node.yes if column.holds(row[node.at], node.v) else node.no
        return node.mu

    def leaves(self, visit):
        """Call visit on every leaf below this node."""
        if self.at is not None:
            self.yes.leaves(visit)
            self.no.leaves(visit)
        else:
            visit(self)

    def gstr(self):
        """This node's goal means, each right-aligned in 9 characters."""
        return "".join("%9s" % show(goal.mid()) for goal in self.here.cols.y)

    def show(self, tbl):
        """Print the whole tree, one line per node:
            marker  n  d2h  goal means ...   the tests on the path
        n is the node's row count and d2h its mu. The leaf with the lowest
        mu is marked UP (best), the highest DOWN (worst). At every split
        the child with the lower mu is printed first."""
        lowest_mu, highest_mu = [math.inf], [-math.inf]

        def note(leaf):
            lowest_mu[0] = min(lowest_mu[0], leaf.mu)
            highest_mu[0] = max(highest_mu[0], leaf.mu)
        self.leaves(note)

        def print_node(node, indent, test_text):
            is_leaf = node.at is None
            marker = UP if is_leaf and node.mu == lowest_mu[0] else DOWN if is_leaf and node.mu == highest_mu[0] else " "
            print("%s%4d %5.2f%s  %s" % (marker, len(node.here.rows), node.mu, node.gstr(), indent + test_text))
            if node.at is not None:
                column = tbl.cols.all[node.at]
                describe = lambda operator: column.name + operator + show(node.v)
                if test_text != "":
                    indent = indent + "|  "          # the root has no test text, so its children are not indented
                if isinstance(column, Sym):
                    first, second = (node.yes, " == "), (node.no, " ~= ")
                else:
                    first, second = (node.yes, " <= "), (node.no, " >  ")
                if second[0].mu < first[0].mu:       # better branch (lower mu) first
                    first, second = second, first
                print_node(first[0], indent, describe(first[1]))
                print_node(second[0], indent, describe(second[1]))

        print(" %4s %5s" % ("n", "d2h") + "".join("%9s" % goal.name for goal in self.here.cols.y))
        print_node(self, "", "")


# =============================================================================
# STATISTICS
# =============================================================================
# Is a difference between two samples real, or just noise? Three cheap
# tests, each asking a different question:
#   cohen   Is the gap between the MEANS big, relative to the spread?
#   cliffs  Do values in one sample tend to beat values in the other?
#   ks      Is the biggest gap between the two cumulative curves significant?
# `same` says two samples are the same only when ALL three agree.

def cohen(xs, ys):
    """Cohen's d: the absolute gap between the two means, in units of the
    pooled standard deviation."""
    x, y = adds(xs), adds(ys)
    pooled_variance = ((x.n - 1) * x.div() ** 2 + (y.n - 1) * y.div() ** 2) / (x.n + y.n - 2)
    return abs(x.mu - y.mu) / (math.sqrt(pooled_variance) + TINY)


def ks(xs, ys):
    """Kolmogorov-Smirnov statistic (xs and ys must be SORTED): the biggest
    vertical gap between the two cumulative curves, scaled so it can be
    compared with a fixed critical value (1.36 for 95% confidence). Both
    lists are walked together, one distinct value at a time."""
    nx, ny = len(xs), len(ys)
    biggest_gap = 0
    x_seen, y_seen = 0, 0          # how many items of each list are <= the current value
    while x_seen < nx and y_seen < ny:
        value = min(xs[x_seen], ys[y_seen])
        while x_seen < nx and xs[x_seen] == value:
            x_seen = x_seen + 1
        while y_seen < ny and ys[y_seen] == value:
            y_seen = y_seen + 1
        biggest_gap = max(biggest_gap, abs(x_seen / nx - y_seen / ny))
    return biggest_gap / ((nx + ny) / (nx * ny)) ** 0.5


def cliffs(xs, ys):
    """Cliff's delta (xs and ys must be SORTED): over every pair (x, y),
    how much more often is x > y than x < y? 0 is perfectly balanced, 1
    means one sample always wins."""
    greater, less = 0, 0
    count_below, count_at_or_below = 0, 0
    for x in xs:
        while count_below < len(ys) and ys[count_below] < x:
            count_below = count_below + 1
            count_at_or_below = count_below
        while count_at_or_below < len(ys) and ys[count_at_or_below] == x:
            count_at_or_below = count_at_or_below + 1
        greater = greater + count_below                       # ys strictly below x
        less = less + len(ys) - count_at_or_below             # ys strictly above x
    return abs(greater - less) / (len(xs) * len(ys))


def same(xs_sorted, ys_sorted, cohen_limit=None, ks_limit=None, cliffs_limit=None):
    """Two SORTED samples count as the same only if every test is under
    its limit (defaults: Cohen 0.35, Cliff's 0.195, KS 1.36)."""
    if cohen(xs_sorted, ys_sorted) > (cohen_limit or 0.35):
        return False
    if cliffs(xs_sorted, ys_sorted) > (cliffs_limit or 0.195):
        return False
    return ks(xs_sorted, ys_sorted) <= (ks_limit or 1.36)


def ranks(results, bigger_is_better=False):
    """Rank treatments. `results` maps a treatment's name to its list of
    numbers. Treatments are sorted by their median, best first (smallest
    first unless bigger_is_better). Walking down that order, each treatment
    shares the rank of the current group leader if `same` cannot tell them
    apart; otherwise it starts a new group with the next rank. Rank 0 is
    the best group. Returns {"winners": [names], "ranks": {name: rank}}."""
    sorted_results = {name: sorted(values) for name, values in results.items()}
    direction = -1 if bigger_is_better else 1
    median = lambda sorted_list: sorted_list[len(sorted_list) // 2]
    names_best_first = keysort(sorted(sorted_results, key=str),
                               lambda name: direction * median(sorted_results[name]))
    rank_of, winners = {}, []
    current_rank, group_leader = -1, None
    for name in names_best_first:
        if group_leader is None or not same(sorted_results[group_leader], sorted_results[name]):
            current_rank = current_rank + 1
            group_leader = name
        if current_rank == 0:
            winners.append(name)
        rank_of[name] = current_rank
    return {"winners": winners, "ranks": rank_of}


srand(the.seed)     # the default stream; callers may reseed later
