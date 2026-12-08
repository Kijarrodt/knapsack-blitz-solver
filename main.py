"""0/1 Knapsack Blitz — exact solver, Python 3.13 stdlib only.

Reads the batch from /input/<id>.in (the only file in /input) and writes
one optimal value per case to /output/<id>.out. Standard input is closed
and standard output is not read, so the program works on files only.

Per case it picks the cheapest exact method the case's bounds allow:
  * every usable item fits  -> their total value (bound 4);
  * DP over capacities      -> when n * W is smallest (bound 1);
  * DP over values          -> when n * total value is smallest (bound 2);
  * meet in the middle      -> when n <= 30 and both DPs are dear (bound 3).
Items heavier than W never help and value-0 items never help, so those
are dropped before the DP runs. A Pareto-frontier exact fallback covers
any case that meets none of the bounds (the bounty guarantees none
exists). All methods are exact; the choice only affects speed.
"""

import os
from bisect import bisect_right

INF = 10 ** 30


def dp_weight(items, W):
    """Max value with capacity W. items: list of (weight, value).

    Plain reversed loop: it allocates nothing per item, which beats the
    list-comprehension / map forms on this runtime.
    """
    dp = [0] * (W + 1)
    for wi, vi in items:
        for w in range(W, wi - 1, -1):
            nv = dp[w - wi] + vi
            if nv > dp[w]:
                dp[w] = nv
    return dp[W]


def dp_value(items, W, total_value):
    """Min weight for each achievable value; answer is the largest
    value whose min weight fits in W."""
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for wi, vi in items:
        for v in range(total_value, vi - 1, -1):
            nw = dp[v - vi] + wi
            if nw < dp[v]:
                dp[v] = nw
    # Largest v with dp[v] <= W, scanned top-down in blocks so the
    # inner test runs as a list comprehension (the answer usually sits
    # near total_value, so the first block often decides it).
    block = 65536
    hi = total_value
    while hi >= 0:
        lo = hi - block
        if lo < -1:
            lo = -1
        found = [v for v in range(hi, lo, -1) if dp[v] <= W]
        if found:
            return found[0]
        hi = lo
    return 0


def _subsets(part, W):
    """All (weight, value) pairs of a half, pruned to the Pareto frontier
    (sorted by weight, strictly increasing value).

    Subsets are doubled item by item and pruned after each item, so the
    list stays at frontier size (usually tiny) instead of 2**len(part).
    """
    subs = [(0, 0)]
    for wi, vi in part:
        merged = sorted(subs + [(w + wi, v + vi) for w, v in subs
                                if w + wi <= W])
        pruned = []
        best_v = -1
        for w, v in merged:
            if v > best_v:
                pruned.append((w, v))
                best_v = v
        subs = pruned
    return subs


def pareto(items, W):
    """Exact fallback: the list of (weight, value) pairs no other pair
    beats, built item by item. Only used if a case somehow meets none
    of the four bounds the bounty guarantees; on guaranteed cases the
    chooser below never reaches it."""
    frontier = [(0, 0)]
    for wi, vi in items:
        cand = [(w + wi, v + vi) for w, v in frontier if w + wi <= W]
        merged = sorted(frontier + cand)
        pruned = []
        best_v = -1
        for w, v in merged:
            if v > best_v:
                pruned.append((w, v))
                best_v = v
        frontier = pruned
    return frontier[-1][1] if frontier else 0


def meet_in_middle(items, W):
    """Exact meet in the middle for n <= 30."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right_w = [w for w, _ in right]
    right_v = [v for _, v in right]
    best = 0
    for w, v in left:
        i = bisect_right(right_w, W - w) - 1
        if i >= 0 and v + right_v[i] > best:
            best = v + right_v[i]
    return best


def solve_case(raw_items, W):
    """Optimal value for one case. raw_items: list of (weight, value)."""
    # Only usable items (weight <= W) with positive value can be in an
    # optimal set; the rest are dropped before any work is done.
    items = [(w, v) for w, v in raw_items if w <= W and v > 0]
    if not items:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v  # bound 4: everything fits

    n = len(items)
    total_v = sum(v for _, v in items)

    cost_w = n * W
    cost_v = n * total_v + total_v  # DP plus the final scan
    cost_m = (1 << (n // 2 + 1)) if n <= 30 else INF
    # A DP array is only built when it fits comfortably in memory;
    # on guaranteed inputs one of the bounds always makes one fit.
    limit = 4_000_000
    if W <= limit and cost_w <= cost_v and cost_w <= cost_m:
        return dp_weight(items, W)
    if total_v <= limit and cost_v <= cost_m:
        return dp_value(items, W, total_v)
    if n <= 30:
        return meet_in_middle(items, W)
    if W <= limit:
        return dp_weight(items, W)
    if total_v <= limit:
        return dp_value(items, W, total_v)
    return pareto(items, W)  # unreachable on guaranteed inputs


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT", "/output")
    names = os.listdir(in_dir)
    in_path = os.path.join(in_dir, names[0])
    with open(in_path, "rb") as f:
        nums = iter(map(int, f.read().split()))
    t = next(nums)
    answers = []
    for _ in range(t):
        n = next(nums)
        W = next(nums)
        raw = [(next(nums), next(nums)) for _ in range(n)]
        answers.append(str(solve_case(raw, W)))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(names[0])[0]
    out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(answers))
        f.write("\n")
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
