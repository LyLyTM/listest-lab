"""Benchmark tables for listest-lab (exact Fraction unless noted)."""

from fractions import Fraction as F
import math
import time

from listest.core import (
    alias_bayes_risk, alias_posterior, allocation_risk,
    covering_lower_bound, crt_bayes_risk, cube_grid_risk,
    entropy_bits, entropy_power_style_bound, gaussian_quantizer,
    list_risk, lock_bayes_risk, normalize, optimal_cover, optimal_list,
    optimal_list_restricted,
)


def fmt(x):
    if isinstance(x, F):
        return f"{float(x):.4g} ({x})" if x.denominator != 1 else str(x.numerator)
    return f"{x:.4g}"


def table1():
    print("== 1. Alias channel n=64, m=8 (A=8 aliases, spacing 8): risk vs k")
    print(" k   oracle      pigeonhole-bound  bound/oracle  topk/lifts  lloyd  restricted")
    post = alias_posterior(64, 8, 0)
    for k in range(1, 10):
        oracle = alias_bayes_risk(64, 8, k)
        bound = covering_lower_bound(8, F(8), k)
        ratio = float(bound / oracle) if oracle else float("nan")
        topk = alias_bayes_risk(64, 8, k, strategy="topk")
        lloyd = alias_bayes_risk(64, 8, k, strategy="lloyd")
        restr = optimal_list_restricted(post, min(k, 8))[0]
        print(f" {k}   {fmt(oracle):>10}  {fmt(bound):>10}        {ratio:.3f}"
              f"        {fmt(topk):>8}  {fmt(lloyd):>6}  {fmt(restr)}")


def table2():
    print("\n== 2. Residue information vs list size (n=64, clean alias)")
    print(" m\\k    1        2       4       8       16      A=64/m")
    for m in (1, 2, 4, 8, 16, 32, 64):
        row = [alias_bayes_risk(64, m, k) for k in (1, 2, 4, 8, 16)]
        print(f" {m:<5} " + "  ".join(f"{fmt(r):>7}" for r in row)
              + f"   {64 // m}")
    print(" risk = 0 exactly iff k*m >= n; at fixed k the risk barely")
    print(" moves with m until the cliff k = A.")


def table3():
    print("\n== 3. Noisy alias n=64, m=8: flip probability p vs k")
    print(" p        k=1      k=2      k=4      k=8")
    for p in (F(0), F(1, 20), F(1, 10), F(1, 5), F(3, 10), F(1, 2),
              F(7, 10), F(9, 10)):
        row = [alias_bayes_risk(64, 8, k, p_flip=p) for k in (1, 2, 4, 8)]
        print(f" {str(p):>5}  " + "  ".join(f"{float(r):8.3f}" for r in row))


def table4():
    print("\n== 4. Lock-or-guess channel n=32: lost-lock prob p vs k")
    print(" prior variance =", fmt(F(32 * 32 - 1, 12)))
    print(" p        k=1      k=2      k=4      k=8")
    for p in (F(0), F(1, 20), F(1, 10), F(1, 5), F(3, 10), F(1, 2),
              F(4, 5), F(1)):
        row = [lock_bayes_risk(32, k, p) for k in (1, 2, 4, 8)]
        print(f" {str(p):>5}  " + "  ".join(f"{float(r):8.3f}" for r in row))
    half = F(32 * 32 - 1, 24)
    for k in (1, 2, 4, 8):
        thr = None
        for i in range(51):
            if lock_bayes_risk(16, k, F(i, 50)) > F(16 * 16 - 1, 24):
                thr = F(i, 50)
                break
        print(f" n=16 threshold (risk > half prior var) k={k}: "
              f"{thr if thr is not None else 'never (even p=1)'}")


def table5():
    print("\n== 5. Gaussian location: D_k (Lloyd-Max, float) and k^2 D_k")
    print(" k    D_k       k^2 D_k   D_k vs 1/k^2")
    for k in range(1, 17):
        d, _ = gaussian_quantizer(k)
        print(f" {k:<3}  {d:.6f}  {k * k * d:.4f}    {k * k * d:.3f}x")
    print(" D_2 closed form 1-2/pi =", 1 - 2 / math.pi)
    print(" Panter-Dite constant sqrt(3) pi/2 =", math.sqrt(3) * math.pi / 2)


def table6():
    print("\n== 6. Dimension: best grid allocation on [0,1]^d, exact")
    print(" d\\k     1        2        4        8        16       64")
    for d in range(1, 5):
        row = []
        for k in (1, 2, 4, 8, 16, 64):
            risk, sides = allocation_risk(d, k)
            row.append(f"{float(risk):.5f}")
        print(f" {d}    " + "  ".join(row))
    for d in range(1, 5):
        print(f" d={d} cube r^d risk r=1..4:",
              [str(cube_grid_risk(d, r)) for r in range(1, 5)],
              " sides at k=64:", allocation_risk(d, 64)[1])


def table7():
    print("\n== 7. CRT moduli vs list size (n=60, clean residues)")
    print(" moduli      aliases  k=1      k=2      k=4")
    for moduli in ([4], [6], [4, 3], [6, 5], [4, 3, 5]):
        a = 60
        for m in moduli:
            a //= m
        row = [crt_bayes_risk(60, moduli, k) for k in (1, 2, 4)]
        print(f" {str(moduli):<11} {a:<8} "
              + "  ".join(f"{fmt(r):>8}" for r in row))


def table8():
    print("\n== 8. Loss variants choose different lists (bimodal posterior)")
    post = normalize({F(0): F(4), F(2): F(1), F(10): F(1), F(12): F(4)})
    for loss in ("sq", "abs"):
        risk, cand = optimal_list(post, 2, loss)
        print(f" {loss}: risk {fmt(risk)}  list {[str(c) for c in cand]}")
    for eps in (F(1), F(3)):
        unc, cand = optimal_cover(post, 2, eps)
        print(f" cover eps={eps}: uncovered {fmt(unc)}  "
              f"list {[str(c) for c in cand]}")
    alias = alias_posterior(64, 8, 0)
    for eps in (F(3), F(4)):
        unc, cand = optimal_cover(alias, 2, eps)
        print(f" alias cover eps={eps} k=2: uncovered {fmt(unc)}  "
              f"list {[str(c) for c in cand]}")


def table9():
    print("\n== 9. Discrete entropy-power transplant is not scale-covariant")
    print(" spacing s   H (bits)  exact risk k=1   (2^2H)/(2 pi e)")
    for s in (F(8), F(1), F(1, 2), F(1, 10), F(1, 100)):
        post = {s * i: F(1, 8) for i in range(8)}
        print(f" {str(s):>7}    {entropy_bits(post):.3f}    "
              f"{fmt(optimal_list(post, 1)[0]):>12}    "
              f"{entropy_power_style_bound(post, 1):.4f}")
    post = {F(0): F(1)}
    print(f" point mass  0.000    0               "
          f"{entropy_power_style_bound(post, 1):.4f}  <- bound violated")


def table10():
    print("\n== 10. Prior skew, list cost, two-point minimax, randomisation")
    prior = normalize({t: F(1, 2) ** (t // 4) for t in range(32)})
    for k in (1, 2, 4, 8):
        print(f" skew prior alias 32/4 k={k}: {fmt(alias_bayes_risk(32, 4, k, prior=prior))}"
              f"   uniform prior: {fmt(alias_bayes_risk(32, 4, k))}")
    risks = [alias_bayes_risk(64, 8, k) for k in range(1, 10)]
    for lam in (F(1), F(4), F(16), F(64), F(256)):
        costs = [r + lam * (k + 1) for k, r in enumerate(risks)]
        best = costs.index(min(costs)) + 1
        print(f" cost lambda={lam} per candidate: optimal k={best}"
              f"  total {fmt(min(costs))}")
    for q in (F(1, 2), F(3, 4), F(9, 10), F(1)):
        post = {F(4): F(1)} if q == 1 else {F(-4): 1 - q, F(4): q}
        print(f" two-point +-4, sign correct q={q}: "
              f"k=1 {fmt(optimal_list(post, 1)[0])}  "
              f"k=2 {fmt(optimal_list(post, 2)[0])}")
    # randomisation census: mixtures of lists never beat the best list
    post = normalize({F(0): F(3), F(3): F(2), F(7): F(1), F(9): F(2)})
    from itertools import combinations
    grid = [F(i) for i in range(10)]
    lists = list(combinations(grid, 2))
    risks_l = [list_risk(post, list(c)) for c in lists]
    best = min(risks_l)
    worst_mix_gap = min(
        (r1 + r2) / 2 - best for r1 in risks_l for r2 in risks_l)
    print(f" randomisation census: {len(lists)} lists, best risk {fmt(best)},"
          f" min over pairwise 50/50 mixtures minus best = {fmt(worst_mix_gap)}")


def main():
    t0 = time.time()
    for fn in (table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10):
        fn()
    print(f"\n[benchmark finished in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
