from csv import reader
from math import sqrt


class NumColumn:
    """A numeric column: count, mean and sum_sq_dev, kept by Welford's method."""

    def __init__(self, name="", position=0):
        self.position = position
        self.name = name
        self.lo = 1e32
        self.hi = -1e32
        self.count = 0
        self.mean = 0
        self.sum_sq_dev = 0
        self.ideal = 0 if name.endswith("-") else 1

    def add(self, value):
        """Add a number, skips ? and words."""
        if value == "?": return value
        if not is_number(value): return value
        self.lo = min(self.lo, value)
        self.hi = max(self.hi, value)
        self.count += 1
        delta = value - self.mean
        self.mean +=  delta / self.count
        self.sum_sq_dev +=  delta * (value - self.mean)
        return value

    def spread(self):
        """Diversity: the standard deviation."""
        if self.count < 2:
            return 0
        return sqrt(max(self.sum_sq_dev, 0) / (self.count - 1))

    def normalize(self, value):
        """Scale a value to 0..1 with min-to-max. "?" comes back as "?"."""
        if value == "?":
            return value
        return (value - self.lo) / (self.hi - self.lo + 1e-32)

    def distance(self, a, b):
        """Gap between two cells; 0..1. Words: 0 if equal, else 1.
        A missing number is as far as possible from the other one."""
        if (a != "?" and not is_number(a)) or (b != "?" and not is_number(b)):
            return 1 if a != b else 0

        if a == "?" and b == "?":
            return 1
        a, b = self.normalize(a), self.normalize(b)
        if a == "?":
            a = 0 if b > 0.5 else 1
        if b == "?":
            b = 0 if a > 0.5 else 1
        return abs(a - b)

    def __sub__(self, other):
        """What is left of self after taking away other; lo and hi are not kept."""
        remaining = self.count - other.count
        if remaining < 1:
            return NumColumn(self.name, self.position)
        delta = other.mean - self.mean
        result = NumColumn(self.name, self.position)
        result.count = remaining
        result.mean = (self.count*self.mean - other.count*other.mean) / remaining
        result.sum_sq_dev = max(0, self.sum_sq_dev - other.sum_sq_dev
                                - delta*delta*self.count*other.count/remaining)
        return result


class Columns:
    """Header names sorted into roles. Suffixes decide the role: `+`/`-` are goals,
     `X` is ignored, and everything else is an input."""

    def __init__(self, names):
        self.names = names
        self.all = []
        self.inputs = []
        self.goals = []
        for position, name in enumerate(names):
            self.all.append(NumColumn(name, position))
            if name[-1] in "+-":
                self.goals.append(self.all[-1])
            elif name[-1] != "X":
                self.inputs.append(self.all[-1])

    def add(self, row):
        """Fold a row into every column"""
        for column in self.all:
            column.add(row[column.position])
        return row


class Table:
    """Rows, plus the column summaries those rows built."""

    def __init__(self, rows):
        """The first row is the header; the rest are data."""
        rows = iter(rows)
        self.rows = []
        self.columns = Columns(next(rows))
        for row in rows:
            self.add(row)

    def add(self, row):
        """Keep the row and update the column summaries."""
        self.rows.append(self.columns.add(row))
        return row

    def has_goals(self, row):
        """True if the row has any goals."""
        return any(row[column.position] != "?" for column in self.columns.goals)

    def cell(self, row, name):
        """The value of a cell in a row by name"""
        for column in self.columns.all:
            if column.name == name:
                return row[column.position]
        return None

    def middle(self, name):
        """The middle value of a column, by name, over all the rows."""
        values = sorted(self.cell(row, name) for row in self.rows)
        return values[len(values) // 2]

    def ideal_distance(self, row, goals=None):
        """Gap between a row's goals and the ideal; 0 is best.
        goals limits it to some goal columns; the default is all of them."""
        goals = self.columns.goals if goals is None else goals
        return minkowski(goals,
                         lambda goal: "?" if row[goal.position] == "?"
                         else abs(goal.normalize(row[goal.position]) - goal.ideal))

    def input_distance(self, row1, row2):
        """Gap between two rows over the input columns; 0..1."""
        return minkowski(self.columns.inputs,
        lambda column: column.distance(row1[column.position],row2[column.position]))

    def nearest_rows(self, row, rows=None):
        """The rows (default: all of them), nearest to `row` first."""
        return sorted(self.rows if rows is None else rows,
                    key=lambda other: self.input_distance(row, other))

    def distance_to_nearest_other(self, row):
        """Distance from a row to its nearest row with a different identity."""
        return min(self.input_distance(row, other)
                   for other in self.rows if other is not row)

    def guess_goals(self, row, known, k=5, columns=None):
        """Guess a row's goals from its k nearest known rows, measured over columns
        (default: all inputs); the mean of each goal, rounded if it is only ever 0 or 1."""
        columns = self.columns.inputs if columns is None else columns
        neighbors = sorted(known, key=lambda other: minkowski(
            columns, lambda c: c.distance(row[c.position], other[c.position])))[:k]
        guesses = {}
        for goal in self.columns.goals:
            mean = sum(n[goal.position] for n in neighbors) / len(neighbors)
            yes_no = all(r[goal.position] in (0, 1) for r in known)
            guesses[goal.name] = round(mean) if yes_no else mean
        return guesses

    def relevant_inputs(self, ys):
        """Input columns, the one whose best cut separates ys most cleanly first."""
        cuts = []
        for column in self.columns.inputs:
            cut = self.best_cut(column, ys)
            if cut is not None:
                cuts.append((cut[0], column.position, column))
        return [column for _, _, column in sorted(cuts, key=lambda c: (c[0], c[1]))]

    def quarter_edge(self, worst=False, goals=None, share=0.25):
        """The distance to best that a quarter of the rows are at or under;
        with worst, at or over. goals limits it to some goal columns."""
        distances = sorted((self.ideal_distance(row, goals) for row in self.rows),
                        reverse=worst)
        return distances[int(len(distances) * share)]

    def estimate_distance(self, row, k=5, goals=None, rows=None, columns=None):
        """The average distance to best of the k nearest rows to row;
        goals limits it to some goal columns;
        rows limits the neighbors to those rows (the default is all of them).
        columns limits nearness to those inputs (default: all inputs)."""
        candidates = self.rows if rows is None else rows
        if columns is None:
            neighbors = self.nearest_rows(row, candidates)[:k]
        else:
            neighbors = sorted(
                (other for other in candidates if other is not row),
                key=lambda other: minkowski(
                    columns,
                    lambda c: c.distance(row[c.position], other[c.position])))[:k]
        return sum(self.ideal_distance(n, goals) for n in neighbors) / len(neighbors)

    def quarter_marks(self, worst=False, goals=None, share=0.25):
        """True for each row in the best quarter (with worst, the worst); False otherwise."""
        edge = self.quarter_edge(worst, goals, share)
        distances = [self.ideal_distance(row, goals) for row in self.rows]
        return [(d >= edge) if worst else (d <= edge) for d in distances]

    def best_cut(self, column, ys, leaf=3):
        """The best "at or under" cut of column for separating ys,
         as (score, value); None if none."""
        pairs = sorted((row[column.position], y) for row, y in zip(self.rows, ys)
                    if row[column.position] != "?")
        whole = summarize(y for _, y in pairs)
        near, best = NumColumn(), None
        for seen, (x, y) in enumerate(pairs, 1):
            near.add(y)
            if (seen < len(pairs) and x != pairs[seen][0]
                    and leaf <= seen <= len(pairs) - leaf):
                score = cut_score(near, whole - near)
                if best is None or score < best[0]:
                    best = (score, x)
        return best

    def widest_gaps(self, row1, row2):
        """The input columns where two rows differ, farthest apart first.."""
        gaps = [(column.distance(row1[column.position], row2[column.position]), column)
                for column in self.columns.inputs]
        return [column for gap, column in sorted(gaps, key=lambda g: g[0], reverse=True)
                if gap > 0]


class Pool:
    """A table whose goals stay hidden until a row is bought."""

    def __init__(self, data):
        self.truth = data[1:]
        self.table = Table([data[0]])
        self.bought = []
        hidden = {goal.position for goal in self.table.columns.goals}
        for row in self.truth:
            self.table.add(["?" if i in hidden else cell for i, cell in enumerate(row)])

    def buy(self, number):
        """Reveal row number's goals and feed them to the goal columns; returns the row."""
        row = self.table.rows[number]
        for goal in self.table.columns.goals:
            row[goal.position] = goal.add(self.truth[number][goal.position])
        self.bought.append(number)
        return row

    def pick(self, budget, rng, start=4, k=3):
        """Spend budget labels, guided by neighbors; return the bought row numbers, best first."""
        for number in rng.sample(range(len(self.truth)), start):
            self.buy(number)
        while len(self.bought) < budget:
            known = [self.table.rows[n] for n in self.bought]
            rest = [n for n in range(len(self.truth)) if n not in self.bought]
            best = min(rest, key=lambda n: self.table.estimate_distance(
                self.table.rows[n], k, rows=known))
            self.buy(best)
        return sorted(self.bought, key=lambda n: self.table.ideal_distance(
            self.table.rows[n]))


def minkowski(columns, column_gap):
    """Root mean square of column_gap over the columns.
    A "?" gap is skipped; 1.0 if none are left."""
    total, count = 0, 0
    for column in columns:
        gap = column_gap(column)
        if gap == "?":
            continue
        count += 1
        total += gap ** 2
    if count == 0:
        return 1.0
    return (total / count) ** 0.5


def cut_score(left, right):
    """The size-weighted spread of the two sides of a cut; lower is better."""
    return ((left.spread() * left.count + right.spread() * right.count)
            / (left.count + right.count + 1e-32))


def summarize(values, column=None):
    """Fold a list or an iterator into a column summary (a NumColumn by default)."""
    column = NumColumn() if column is None else column
    for value in values:
        column.add(value)
    return column


def cohens_d(xs, ys):
    """Gap between the MEANS, in pooled standard deviations."""
    x_summary = summarize(xs)
    y_summary = summarize(ys)
    n = x_summary.count
    m = y_summary.count
    pooled_sd = sqrt(((n - 1) * x_summary.spread() ** 2
                      + (m - 1) * y_summary.spread() ** 2) / (n + m - 2))
    return abs(x_summary.mean - y_summary.mean) / (pooled_sd + 1e-32)


def kolmogorov_smirnov(xs, ys):
    """Widest gap between the two cdfs, in critical units: over 1.36
    means different at the 95% level. Two pointers walk the merged
    values once, so it is linear, not quadratic."""
    x_count = len(xs)
    y_count = len(ys)
    widest = 0
    x_seen = 0
    y_seen = 0
    while x_seen < x_count and y_seen < y_count:
        value = min(xs[x_seen], ys[y_seen])
        while x_seen < x_count and xs[x_seen] == value:
            x_seen += 1
        while y_seen < y_count and ys[y_seen] == value:
            y_seen += 1
        widest = max(widest, abs(x_seen / x_count - y_seen / y_count))
    return widest / ((x_count + y_count) / (x_count * y_count)) ** 0.5


def cliffs_delta(xs, ys):
    """How lopsided the pairwise comparisons are; 0..1. `below` counts
    ys under x, `at_or_below` counts ys at or under x; both only
    advance, so the n*m pairs are tallied in n+m steps."""
    greater = 0
    less = 0
    below = 0
    at_or_below = 0
    for x in xs:
        while below < len(ys) and ys[below] < x:
            below += 1
            at_or_below = below
        while at_or_below < len(ys) and ys[at_or_below] == x:
            at_or_below += 1
        greater += below
        less += len(ys) - at_or_below
    return abs(greater - less) / (len(xs) * len(ys))


def statistically_same(xs, ys, cohen_limit=.35, ks_limit=1.36,
                       cliffs_limit=.195):
    """No real difference only if all three tests agree."""
    sorted_xs = sorted(xs)
    sorted_ys = sorted(ys)
    return (cohens_d(sorted_xs, sorted_ys) <= cohen_limit
            and cliffs_delta(sorted_xs, sorted_ys) <= cliffs_limit
            and kolmogorov_smirnov(sorted_xs, sorted_ys) <= ks_limit)


def rank_lists(lists):
    """Rank distance lists, smaller medians first and ties sharing a rank."""
    ranked = sorted(lists, key=lambda name:
                    sorted(lists[name])[len(lists[name]) // 2])
    ranks = {}
    head = None
    rank = -1
    for name in ranked:
        values = sorted(lists[name])
        if head is None or not statistically_same(sorted(lists[head]), values):
            rank += 1
            head = name
        ranks[name] = rank
    return ranks


def ingest_csv_data(path):
    """
    Read a CSV file into a list of rows. The first row is the header.
    Blank lines are skipped. Each data cell becomes an int, a float, a
    word, or "?" for a missing value.
    """
    data = []
    with open(path, "r", newline="") as f:
        for row in reader(f):
            if not row or all(not cell.strip() for cell in row):
                continue
            if not data:
                data.append(row)
            else:
                data.append([coerce(cell) for cell in row])
    return data


def coerce(cell):
    """Turn one cell into an int or a float if it can be; otherwise keep the text."""
    cell = cell.strip()
    if cell == "?":
        return "?"
    for kind in (int, float):
        try:
            return kind(cell)
        except ValueError:
            pass
    return cell


def is_number(value):
    """True for an int or a float."""
    return isinstance(value, (int, float))
