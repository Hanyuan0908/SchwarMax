#!/bin/bash
# Repeated seeds for the symmetry libraries (run_sym_test.py): seed 7 at M_bh 1e4, 3e4 and seeds 1, 2 at 1e4,
# 2e4 (truth), 3e4, each with its own tail-orbit seed. With run_all_sym.sh this gives 4 IC seeds (0, 7, 1, 2) at
# 1e4, 2e4 and 3e4 (and seed 0 at M_bh = 0).
set -e
cd "$(dirname "$0")"
export MEM_LIMIT_GB=${MEM_LIMIT_GB:-12}
PY=${PY:-$HOME/miniforge3/envs/astro312/bin/python}
D=dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132
$PY run_sym_test.py ${D}_s7.npz M_bh=1e4 tail_seed=20261035 tag=sym_mbh1e4_s7
$PY run_sym_test.py ${D}_s7.npz M_bh=3e4 tail_seed=20261035 tag=sym_mbh3e4_s7
for s in 1 2; do
  ts=$((20261028 + s))
  $PY run_sym_test.py ${D}_s$s.npz tail_seed=$ts tag=sym_truth_s$s
  $PY run_sym_test.py ${D}_s$s.npz M_bh=1e4 tail_seed=$ts tag=sym_mbh1e4_s$s
  $PY run_sym_test.py ${D}_s$s.npz M_bh=3e4 tail_seed=$ts tag=sym_mbh3e4_s$s
done
