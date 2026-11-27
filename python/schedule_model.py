"""Cycle schedule of one encoder block on the shared multiplier pool, for attention variants
that are not built yet. Only arithmetic: no RTL, no simulation.

Resources of one block (from rtl/transformer_block_head_serial.sv on this branch):
  pool     81,920 signed 9 x 9 multipliers; an 8-bit product takes 1, a 16-bit product 4
  softmax  each of the three softmax steps (centre, exp + sum, divide) handles 2,500 values
           per cycle (one 50 x 50 score matrix)
  table    p ln p lookups of MonarchAttention, TABLE reads per cycle (50 in the Monarch RTL
           of perf/joaquin-part4)
A step takes the cycles of its scarcest resource. Steps of one group of heads run in order;
groups of g heads are processed together.

  overlap  the Q K V projections of the next group run while the current group is in its
           softmax (the pool is idle then); needs a second set of Q, K, V registers

The fixed part of a block (IDLE, LN1, RES1, LN2, FC1 5, GELU, FC2 5, RES2, DONE) is 17 cycles.
Latency of an image = 6 x (block - 1) + 3 when every block keeps the same number of heads.

Usage: python python/schedule_model.py
"""
import math

T, D, DH = 50, 64, 16
CAP = {"pool": 81920, "softmax": 2500, "table": 50}
FIXED = 17


def cycles(demand, cap):
    return max(1, max(math.ceil(v / cap[r]) for r, v in demand.items()))


def qkv(g):
    return ("QKV", {"pool": T * 3 * DH * g * D})


def normal(g, pieces=1):
    """Softmax attention; pieces = 1 for 8-bit products, 4 for 16-bit."""
    sm = {"softmax": T * T * g}
    return [qkv(g), ("QK", {"pool": T * T * DH * g * pieces}), ("sm", sm), ("sm", sm), ("sm", sm),
            ("PV", {"pool": T * T * DH * g * pieces})]


def monarch(g, block=5):
    m = T // block
    r_sm = {"softmax": g * m * block * block}
    l_sm = {"softmax": g * T * m}
    return [qkv(g), ("R", {"pool": g * m * block * block * DH}), ("sm", r_sm), ("sm", r_sm), ("sm", r_sm),
            ("RK RV", {"pool": 2 * g * m * block * block * DH, "table": g * m * block * block}),
            ("L", {"pool": g * T * m * DH}), ("sm", l_sm), ("sm", l_sm), ("sm", l_sm),
            ("Ly", {"pool": g * T * m * DH})]


def schedule(steps_of_group, groups, cap, overlap):
    """Greedy list schedule. Returns the attention makespan in cycles."""
    busy = {r: [] for r in cap}                  # resource -> list of (start, end)
    done = {}                                    # (group, step index) -> end time

    def free(r, t, dur):
        return all(e <= t or s >= t + dur for s, e in busy[r])

    for gi in range(groups):
        steps = steps_of_group()
        for si, (name, demand) in enumerate(steps):
            dur = cycles(demand, cap)
            if si > 0:
                est = done[gi, si - 1]
            elif gi == 0:
                est = 0
            elif overlap:                        # previous QKV done, and the one before that group finished
                est = max(done[gi - 1, 0], done.get((gi - 2, len(steps) - 1), 0))
            else:
                est = done[gi - 1, len(steps) - 1]
            t = est
            while not all(free(r, t, dur) for r in demand):
                t += 1
            for r in demand:
                busy[r].append((t, t + dur))
            done[gi, si] = t + dur
    return max(done.values())


def block_cycles(kind, heads, g, overlap=False, table=50, softmax=2500, pieces=1):
    cap = dict(CAP, table=table, softmax=softmax)
    g = min(g, heads)
    make = (lambda: normal(g, pieces)) if kind == "normal" else (lambda: monarch(g))
    return FIXED + schedule(make, heads // g, cap, overlap)


def main():
    print("check against the simulated RTL (block cycles / latency):")
    for heads, sim in ((4, (45, 267)), (2, (31, 183))):
        b = block_cycles("normal", heads, 1)
        print(f"  INT8 attention, {heads} heads: model {b} / {6 * (b - 1) + 3}, simulated {sim[0]} / {sim[1]}")
    for heads, sim in ((4, (53, 315)), (2, (35, 207))):
        b = block_cycles("normal", heads, 1, pieces=4)
        print(f"  16-bit attention, {heads} heads: model {b} / {6 * (b - 1) + 3}, simulated {sim[0]} / {sim[1]}")

    variants = [
        ("normal, 1 cabeza a la vez (construido)", "normal", 1, {}, "-"),
        ("normal, 1 a la vez, solapando QKV", "normal", 1, {"overlap": True}, "registros Q K V dobles"),
        ("normal, 4 a la vez", "normal", 4, {}, "-"),
        ("normal, 4 a la vez, softmax x4", "normal", 4, {"softmax": 10000}, "softmax 4 veces más grande"),
        ("normal, 4 a la vez, softmax x4, solapando", "normal", 4, {"softmax": 10000, "overlap": True}, "softmax x4, registros dobles"),
        ("Monarch, 1 a la vez, tabla 50", "monarch", 1, {}, "tabla p ln p"),
        ("Monarch, 1 a la vez, tabla 250", "monarch", 1, {"table": 250}, "tabla x5"),
        ("Monarch, 4 a la vez, tabla 50", "monarch", 4, {}, "tabla p ln p"),
        ("Monarch, 4 a la vez, tabla 1000", "monarch", 4, {"table": 1000}, "tabla x20"),
        ("Monarch, 4 a la vez, tabla 1000, solapando", "monarch", 4, {"table": 1000, "overlap": True}, "tabla x20, registros dobles"),
        ("Monarch, 1 a la vez, tabla 250, solapando", "monarch", 1, {"table": 250, "overlap": True}, "tabla x5, registros dobles"),
    ]
    print(f"\n{'variant':46s} {'4 heads: block/latency':>24s} {'2 heads: block/latency':>24s}  extra hardware")
    for name, kind, g, opts, extra in variants:
        cols = []
        for heads in (4, 2):
            b = block_cycles(kind, heads, g, **opts)
            cols.append(f"{b} / {6 * (b - 1) + 3}")
        print(f"{name:46s} {cols[0]:>24s} {cols[1]:>24s}  {extra}")


if __name__ == "__main__":
    main()
