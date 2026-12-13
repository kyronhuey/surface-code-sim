#!/usr/bin/env python3
"""Surface-code memory scaling: how logical error changes with code distance.

Model: Stim's rotated surface-code Z-memory ("surface_code:rotated_memory_z"),
distance d, rounds = d, uniform circuit-level depolarizing noise where all four
standard Stim noise parameters equal p. Decoded with PyMatching (minimum-weight
perfect matching) on the decomposed detector error model.

Usage:
  python simulate.py --p-pct 0.1 0.2 0.5 1.0 --distances 3 5 7 --shots 200000 --seed 1 --out my_points.csv
  python simulate.py --reproduce data/points.csv --out check.csv   # reruns every row with its recorded seed
"""
import argparse, csv, time
import numpy as np
import stim
import pymatching


def memory_circuit(d, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=d,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p)


def logical_failures(d, p, shots, seed, batch=200_000):
    """Sample the given number of shots with one seeded sampler, decode, count
    logical failures. With batch >= shots this is a single sample() call."""
    circ = memory_circuit(d, p)
    dem = circ.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    sampler = circ.compile_detector_sampler(seed=seed)
    fails, left = 0, shots
    while left > 0:
        n = min(batch, left)
        dets, obs = sampler.sample(shots=n, separate_observables=True)
        pred = matching.decode_batch(dets)
        fails += int(np.count_nonzero(np.any(pred != obs, axis=1)))
        left -= n
    return fails


def per_round(p_fail, rounds):
    """Per-shot failure -> per-round logical error, assuming independent flips each round."""
    return 0.5 * (1 - (1 - 2 * p_fail) ** (1 / rounds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-pct", nargs="+", type=float)
    ap.add_argument("--distances", nargs="+", type=int, default=[3, 5, 7])
    ap.add_argument("--shots", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=1, help="base seed; each point gets base + index")
    ap.add_argument("--batch", type=int, default=200_000)
    ap.add_argument("--reproduce", help="CSV with p_pct,d,shots,seed[,batch] columns to rerun exactly")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.reproduce:
        jobs = [(float(r["p_pct"]), int(r["d"]), int(r["shots"]), int(r["seed"]), int(r.get("batch") or r["shots"]))
                for r in csv.DictReader(open(a.reproduce))]
    else:
        jobs = [(p, d, a.shots, a.seed + i, a.batch)
                for i, (p, d) in enumerate((p, d) for p in a.p_pct for d in a.distances)]
    rows = []
    for p_pct, d, shots, seed, batch in jobs:
        t = time.time()
        k = logical_failures(d, p_pct / 100, shots, seed, batch)
        eps = per_round(k / shots, d)
        rows.append(dict(p_pct=p_pct, d=d, rounds=d, shots=shots, errors=k, P_fail=k / shots,
                         eps_per_round=eps, seed=seed, batch=batch))
        print(f"p={p_pct}% d={d} shots={shots} errors={k} eps/round={eps:.4g} ({time.time()-t:.1f}s)", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
