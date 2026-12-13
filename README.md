# Surface-code memory scaling: textbook simulation

Code and data behind the Plain Quantum video "Bigger Isn't Always Better for Quantum Error Correction".

## Model
- Rotated surface-code memory (Stim `surface_code:rotated_memory_z`), rounds = distance.
- Uniform circuit noise: the same probability p on all four Stim noise channels (after_clifford_depolarization, before_round_data_depolarization, before_measure_flip_probability, after_reset_flip_probability).
- Decoder: minimum-weight perfect matching (PyMatching).
- Distances 3, 5, 7; p from 0.1% to 3%.
- Per-round logical error: eps = 0.5 * (1 - (1 - 2*P_fail)^(1/rounds)).

## Results (data/points.csv, data/rerun_p0.1_10M.csv)
- Threshold (curve crossing) about 1.2% physical error.
- At p = 0.1% (10M shots per distance, seed 20261212): 7,964 / 1,265 / 164 logical failures at d = 3 / 5 / 7; eps per round 2.66e-4 / 2.53e-5 / 2.34e-6 (about 10x suppression per size step).
- At p = 3%, logical error grows with distance.
- A 3% per-round logical error at d = 3 maps to about p = 1.23% on this curve (illustrative only; memory model, not lattice surgery).

Note: the video's chart uses the 10M-shot rows in data/rerun_p0.1_10M.csv for p = 0.1% (replacing the 200k-shot rows in data/points.csv, where d = 7 saw only 6 failures); all other points come from data/points.csv.

## Reproduce
```
pip install -r requirements.txt
python simulate.py --p-pct 0.1 --distances 3 5 7 --shots 10000000 --seed 20261212 --batch 250000 --out rerun.csv
python simulate.py --reproduce data/points.csv     # re-runs rows with their stored seeds
```
Seeds are stored per row, so results reproduce exactly with the pinned versions.

## Limits
Textbook model only: uniform noise, memory (not logical operations), no leakage, crosstalk, drift or correlated noise, distances 3-7 only. It does not test or reproduce any specific hardware result.

## Licenses
Uses Stim (Apache-2.0, https://github.com/quantumlib/Stim) and PyMatching (Apache-2.0, https://github.com/oscarhiggott/PyMatching).
