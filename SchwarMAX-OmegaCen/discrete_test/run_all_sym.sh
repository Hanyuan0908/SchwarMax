#!/bin/bash
# Symmetry-copy smoothness test (run_sym_test.py, analyse_sym.py): 5000 dict orbits + 500 tail orbits, twins,
# 4 images, f_h 0.1, xi 0 and 3. The tail ICs of the seed-7 library use their own seed. The analysis runs after
# the first three libraries (noise and the M_bh = 0 signal) and again at the end.
set -e
cd "$(dirname "$0")"
export MEM_LIMIT_GB=${MEM_LIMIT_GB:-12}
PY=${PY:-$HOME/miniforge3/envs/astro312/bin/python}
D=dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132
$PY run_sym_test.py $D.npz tag=sym_truth_s0
$PY run_sym_test.py ${D}_s7.npz tail_seed=20261035 tag=sym_truth_s7
$PY run_sym_test.py $D.npz M_bh=0 tag=sym_mbh0_s0
$PY analyse_sym.py sym_truth_s0 seed=sym_truth_s7 mbh=sym_mbh0_s0 || true
$PY run_sym_test.py $D.npz M_bh=1e4 tag=sym_mbh1e4_s0
$PY run_sym_test.py $D.npz M_bh=3e4 tag=sym_mbh3e4_s0
$PY analyse_sym.py sym_truth_s0 seed=sym_truth_s7 mbh=sym_mbh0_s0,sym_mbh1e4_s0,sym_mbh3e4_s0 nnls=1 || true
