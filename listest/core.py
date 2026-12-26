"""Exact small-model laboratory for k-list estimation.

Inspired by Neri Merhav, "Lower Bounds for List Estimation",
arXiv:2612.38721 (submitted 23 Dec 2026).  Only the abstract was read;
every formalisation below is the lab's own.  The lab does not reproduce
the paper's Chazan-Zakai-Ziv / Van Trees / local-minimax proofs.

Model: a discrete parameter theta on a finite grid with rational prior,
an observation channel with rational transition probabilities, and an
estimator that outputs a list of k candidates.  The loss is the squared
distance from theta to the nearest candidate (absolute-distance and
epsilon-coverage variants included).  All discrete risks are exact
``Fraction`` values.  The oracle list for a posterior is computed by
dynamic programming over contiguous cells of the sorted support: for
squared loss the optimal candidate of a cell is its posterior mean, for
absolute loss a posterior median, so an optimal list is a partition of
the support into at most k contiguous cells.

Only the Gaussian-quantizer constants D_k (Lloyd-Max iteration) and
entropies use floating point.
"""

from fractions import Fraction
from itertools import combinations
import math

F = Fraction


# ---------------------------------------------------------------- basics

def normalize(weights):
    """dict value -> weight  ==>  dict value -> probability (Fraction)."""
    total = sum(weights.values(), F(0))
    if total <= 0:
        raise ValueError("weights must have positive total")
    return {x: w / total for x, w in weights.items() if w > 0}


def list_risk(posterior, candidates, loss="sq"):
    """Exact posterior risk of a fixed candidate list."""
    if not candidates:
        raise ValueError("empty list")
    total = F(0)
    for x, w in posterior.items():
        d = min(abs(x - c) for c in candidates)
        if loss == "sq":
            total += w * d * d
        elif loss == "abs":
            total += w * d
        else:
            raise ValueError(loss)
    return total


class _Prefix:
    """Prefix sums of w, w*x, w*x^2 for O(1) exact cell costs."""

    def __init__(self, xs, ws):
        self.xs, self.ws = xs, ws
        self.pw = [F(0)]
        self.px = [F(0)]
        self.px2 = [F(0)]
        for x, w in zip(xs, ws):
            self.pw.append(self.pw[-1] + w)
            self.px.append(self.px[-1] + w * x)
            self.px2.append(self.px2[-1] + w * x * x)

    def cell(self, i, j, loss):
        """Optimal one-candidate cost for support slice xs[i:j]."""
        wsum = self.pw[j] - self.pw[i]
        if wsum == 0:
            return F(0), self.xs[i]
        if loss == "sq":
            sx = self.px[j] - self.px[i]
            mean = sx / wsum
            cost = (self.px2[j] - self.px2[i]) - sx * mean
            return cost, mean
        if loss == "abs":
            # weighted median: first index reaching half the cell weight
            target = self.pw[i] + wsum / 2
            lo, hi = i, j - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if self.pw[mid + 1] >= target:
                    hi = mid
                else:
                    lo = mid + 1
            c = self.xs[lo]
            left_w = self.pw[lo] - self.pw[i]
            left_x = self.px[lo] - self.px[i]
            right_w = self.pw[j] - self.pw[lo + 1]
            right_x = self.px[j] - self.px[lo + 1]
            cost = c * left_w - left_x + right_x - c * right_w
            return cost, c
        raise ValueError(loss)


def optimal_list(posterior, k, loss="sq"):
    """Oracle k-list by DP over contiguous cells.  Returns (risk, list)."""
    if k < 1:
        raise ValueError("k >= 1")
    xs = sorted(posterior)
    ws = [posterior[x] for x in xs]
    n = len(xs)
    k = min(k, n)
    # cost[i][j]: one candidate covering xs[i:j]
    prefix = _Prefix(xs, ws)
    cost = [[None] * (n + 1) for _ in range(n)]
    centre = [[None] * (n + 1) for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n + 1):
            cost[i][j], centre[i][j] = prefix.cell(i, j, loss)
    INF = None
    dp = [[INF] * (n + 1) for _ in range(k + 1)]
    cut = [[None] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = F(0)
    for t in range(1, k + 1):
        for j in range(1, n + 1):
            best = None
            for i in range(t - 1, j):
                if dp[t - 1][i] is None:
                    continue
                val = dp[t - 1][i] + cost[i][j]
                if best is None or val < best[0]:
                    best = (val, i)
            if best is not None:
                dp[t][j], cut[t][j] = best
    risk = dp[k][n]
    candidates = []
    j = n
    for t in range(k, 0, -1):
        i = cut[t][j]
        candidates.append(centre[i][j])
        j = i
    return risk, sorted(candidates)


def optimal_cover(posterior, k, eps):
    """Max posterior mass within eps of some candidate (exact).

    Returns (uncovered_mass, candidates).  DP over sorted support with
    intervals of length 2*eps.
    """
    xs = sorted(posterior)
    ws = [posterior[x] for x in xs]
    n = len(xs)
    # reach[i] = largest j with xs[j-1] - xs[i] <= 2 eps
    reach = []
    j = 0
    for i in range(n):
        j = max(j, i + 1)
        while j < n and xs[j] - xs[i] <= 2 * eps:
            j += 1
        reach.append(j)
    prefix = [F(0)]
    for w in ws:
        prefix.append(prefix[-1] + w)
    dp = [[F(-1)] * (n + 1) for _ in range(k + 1)]
    choice = [[None] * (n + 1) for _ in range(k + 1)]
    for i in range(n + 1):
        dp[0][i] = F(0)
    for t in range(1, k + 1):
        for i in range(n, -1, -1):
            # skip xs[i]
            best, how = (dp[t][i + 1], ("skip", i + 1)) if i < n else (F(0), None)
            if i < n:
                r = reach[i]
                val = (prefix[r] - prefix[i]) + dp[t - 1][r]
                if val > best:
                    best, how = val, ("take", r)
            dp[t][i], choice[t][i] = best, how
    candidates = []
    t, i = k, 0
    while t > 0 and i < n:
        how = choice[t][i]
        if how is None:
            break
        kind, nxt = how
        if kind == "take":
            candidates.append(xs[i] + eps)
            t -= 1
        i = nxt
    return F(1) - dp[k][0], candidates


def optimal_list_restricted(posterior, k):
    """Oracle k-list with candidates restricted to the support itself.

    DP over contiguous cells; each cell centre is the support point
    closest to the cell mean.  Exact.
    """
    xs = sorted(posterior)
    ws = [posterior[x] for x in xs]
    n = len(xs)
    k = min(k, n)
    prefix = _Prefix(xs, ws)
    cost = [[None] * (n + 1) for _ in range(n)]
    centre = [[None] * (n + 1) for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n + 1):
            _, mean = prefix.cell(i, j, "sq")
            c = min(xs[i:j], key=lambda x: (abs(x - mean), x))
            centre[i][j] = c
            cost[i][j] = sum(w * (x - c) ** 2
                             for x, w in zip(xs[i:j], ws[i:j]))
    dp = [[None] * (n + 1) for _ in range(k + 1)]
    cut = [[None] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = F(0)
    for t in range(1, k + 1):
        for j in range(1, n + 1):
            best = None
            for i in range(t - 1, j):
                if dp[t - 1][i] is None:
                    continue
                val = dp[t - 1][i] + cost[i][j]
                if best is None or val < best[0]:
                    best = (val, i)
            if best is not None:
                dp[t][j], cut[t][j] = best
    candidates = []
    j = n
    for t in range(k, 0, -1):
        i = cut[t][j]
        candidates.append(centre[i][j])
        j = i
    return dp[k][n], sorted(candidates)


def brute_force_list_risk(posterior, k, candidate_grid, loss="sq"):
    """Oracle over lists drawn from a finite grid (for DP cross-checks)."""
    best = None
    for cand in combinations(candidate_grid, k):
        r = list_risk(posterior, list(cand), loss)
        if best is None or r < best[0]:
            best = (r, list(cand))
    return best


# ---------------------------------------------------------------- channels

def alias_posterior(n, m, y, p_flip=F(0), prior=None):
    """theta in {0..n-1}; Y = theta mod m w.p. 1-p, else uniform other.

    Returns the exact posterior given Y = y.
    """
    if prior is None:
        prior = {t: F(1, n) for t in range(n)}
    weights = {}
    for t, pt in prior.items():
        if t % m == y:
            like = 1 - p_flip
        else:
            like = p_flip / (m - 1) if m > 1 else F(0)
        if like > 0:
            weights[F(t)] = pt * like
    return normalize(weights)


def alias_bayes_risk(n, m, k, p_flip=F(0), strategy="oracle", prior=None):
    """Exact Bayes k-list risk of the alias channel, averaged over Y."""
    if prior is None:
        prior = {t: F(1, n) for t in range(n)}
    total = F(0)
    for y in range(m):
        py = F(0)
        weights = {}
        for t, pt in prior.items():
            like = (1 - p_flip) if t % m == y else (
                p_flip / (m - 1) if m > 1 else F(0))
            py += pt * like
            if like > 0:
                weights[F(t)] = pt * like
        if py == 0:
            continue
        post = normalize(weights)
        total += py * strategy_risk(post, k, strategy, hint=y, m=m)
    return total


def lock_posterior(n, y, p_lost):
    """theta in {0..n-1} uniform; Y = theta w.p. 1-p, else uniform on
    all n values (a receiver that either locks or guesses blindly)."""
    weights = {}
    for t in range(n):
        like = p_lost / n + ((1 - p_lost) if t == y else F(0))
        if like > 0:
            weights[F(t)] = like
    return normalize(weights)


def lock_bayes_risk(n, k, p_lost, strategy="oracle"):
    total = F(0)
    for y in range(n):
        post = lock_posterior(n, y, p_lost)
        total += strategy_risk(post, k, strategy, hint=y) / n
    return total


def strategy_risk(posterior, k, strategy="oracle", hint=None, m=None):
    if strategy == "oracle":
        return optimal_list(posterior, k)[0]
    if strategy == "topk":
        # k most probable support points (ties: smallest first)
        ranked = sorted(posterior.items(), key=lambda kv: (-kv[1], kv[0]))
        cand = [x for x, _ in ranked[:k]]
        return list_risk(posterior, cand)
    if strategy == "lifts":
        # naive de-aliasing: first k lifts of the observed residue
        if hint is None or m is None:
            raise ValueError("lifts needs hint and m")
        cand = [F(hint + i * m) for i in range(k)]
        return list_risk(posterior, cand)
    if strategy == "mean":
        mean = sum(w * x for x, w in posterior.items())
        return list_risk(posterior, [mean] * k)
    if strategy == "lloyd":
        return list_risk(posterior, lloyd_list(posterior, k))
    raise ValueError(strategy)


def lloyd_list(posterior, k, rounds=200):
    """Deterministic Lloyd (k-means) list from quantile seeds, exact."""
    xs = sorted(posterior)
    # seeds: support points at cumulative-weight quantiles (i+1/2)/k
    seeds = []
    cum = F(0)
    targets = [F(2 * i + 1, 2 * k) for i in range(k)]
    ti = 0
    for x in xs:
        cum += posterior[x]
        while ti < k and cum >= targets[ti]:
            seeds.append(x)
            ti += 1
    while len(seeds) < k:
        seeds.append(xs[-1])
    centres = seeds[:k]
    for _ in range(rounds):
        cells = [[] for _ in range(k)]
        for x in xs:
            j = min(range(k), key=lambda j: (abs(x - centres[j]), j))
            cells[j].append(x)
        new = []
        for j, cell in enumerate(cells):
            if cell:
                wsum = sum(posterior[x] for x in cell)
                new.append(sum(posterior[x] * x for x in cell) / wsum)
            else:
                new.append(centres[j])
        if new == centres:
            break
        centres = new
    return centres


# ---------------------------------------------------------------- bounds

def covering_lower_bound(n_alias, spacing, k):
    """Pigeonhole bound for A equally likely aliases spaced `spacing`.

    One candidate lies within < spacing/2 of at most one alias, so at
    least A-k aliases are at distance >= spacing/2 from every candidate.
    """
    if k >= n_alias:
        return F(0)
    return F(n_alias - k, n_alias) * spacing ** 2 / 4


def entropy_bits(posterior):
    return -sum(float(w) * math.log2(float(w)) for w in posterior.values())


def entropy_power_style_bound(posterior, k):
    """(1/(2 pi e)) 2^{2(H - log2 k)} with H the *discrete* entropy.

    The paper's entropy-power bound uses differential entropy of a
    continuous posterior; this discrete transplant is included to show
    exactly where it breaks (it is not scale-covariant).
    """
    return 2.0 ** (2.0 * (entropy_bits(posterior) - math.log2(k))) / (2 * math.pi * math.e)


# ---------------------------------------------------------------- dimension

def cube_grid_risk(d, r):
    """Exact MSE of an r^d grid list for theta uniform on [0,1]^d."""
    return F(d, 12 * r * r)


def allocation_risk(d, k):
    """Best axis-aligned grid allocation prod r_i <= k on [0,1]^d.

    Returns (risk, sides).  Exact; searches side lengths up to k.
    """
    best = [None]

    def rec(axis, budget, sides, risk):
        if axis == d:
            if best[0] is None or risk < best[0][0]:
                best[0] = (risk, tuple(sides))
            return
        s = 1
        while s <= budget:
            sides.append(s)
            rec(axis + 1, budget // s, sides, risk + F(1, 12 * s * s))
            sides.pop()
            s += 1

    rec(0, k, [], F(0))
    return best[0]


# ---------------------------------------------------------------- Gaussian

def gaussian_quantizer(k, iters=400, grid=20001, span=8.0):
    """Lloyd-Max k-point quantizer of N(0,1): returns (D_k, points).

    Numerical (Simpson grid); D_1 = 1 and D_2 = 1 - 2/pi are known
    closed forms used as cross-checks in the tests.
    """
    if k == 1:
        return 1.0, [0.0]
    xs = [-span + 2 * span * i / (grid - 1) for i in range(grid)]
    h = xs[1] - xs[0]
    pdf = [math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi) for x in xs]
    # seeds at Gaussian quantiles via a crude inverse-CDF walk
    cdf = []
    acc = 0.0
    for i, p in enumerate(pdf):
        acc += p * h
        cdf.append(acc)
    points = []
    for j in range(k):
        target = (j + 0.5) / k
        idx = min(range(grid), key=lambda i: abs(cdf[i] - target))
        points.append(xs[idx])
    # prefix sums over the grid for O(k) Lloyd steps
    pw = [0.0]
    px = [0.0]
    px2 = [0.0]
    for x, p in zip(xs, pdf):
        pw.append(pw[-1] + p)
        px.append(px[-1] + x * p)
        px2.append(px2[-1] + x * x * p)
    import bisect
    for _ in range(iters):
        bounds = [-span] + [(points[j] + points[j + 1]) / 2
                             for j in range(k - 1)] + [span]
        idx = [0] + [bisect.bisect_left(xs, b) for b in bounds[1:-1]] + [grid]
        new = []
        for j in range(k):
            a, b = idx[j], idx[j + 1]
            den = pw[b] - pw[a]
            new.append((px[b] - px[a]) / den if den > 0 else points[j])
        if max(abs(a - b) for a, b in zip(new, points)) < 1e-13:
            points = new
            break
        points = new
    bounds = [-span] + [(points[j] + points[j + 1]) / 2
                         for j in range(k - 1)] + [span]
    idx = [0] + [bisect.bisect_left(xs, b) for b in bounds[1:-1]] + [grid]
    dist = 0.0
    for j in range(k):
        a, b = idx[j], idx[j + 1]
        dist += (px2[b] - px2[a]) - 2 * points[j] * (px[b] - px[a]) \
            + points[j] ** 2 * (pw[b] - pw[a])
    return dist * h, points


# ---------------------------------------------------------------- CRT

def crt_alias_count(n, moduli):
    """Number of theta in {0..n-1} sharing one residue vector.

    With pairwise coprime moduli the count is n / prod(moduli) when the
    product divides n; computed by brute force here.
    """
    from collections import Counter
    counts = Counter(tuple(t % m for m in moduli) for t in range(n))
    return counts


def crt_bayes_risk(n, moduli, k):
    """Exact Bayes k-list risk given theta mod m for each m in moduli."""
    groups = {}
    for t in range(n):
        key = tuple(t % m for m in moduli)
        groups.setdefault(key, []).append(t)
    total = F(0)
    for members in groups.values():
        post = {F(t): F(1, len(members)) for t in members}
        total += F(len(members), n) * optimal_list(post, k)[0]
    return total
