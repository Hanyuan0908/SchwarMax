#!/bin/bash
# The five libraries of the smoothness test, one after another (CPU, lax.map batches of 128 orbits), then the
# analysis. Big arrays go to $DISCRETE_SCRATCH (default ~/schwarmax_scratch/discrete_test), ~1 GB per library.
#   truth_s0   truth, the default initial conditions        truth_s7   truth, initial conditions of seed 7
#   mbh0_s0, mbh1e4_s0, mbh3e4_s0                            other BH masses, the default initial conditions
set -e
cd "$(dirname "$0")"
export MEM_LIMIT_GB=${MEM_LIMIT_GB:-12}
PY=${PY:-$HOME/miniforge3/envs/astro312/bin/python}
D=dict_v2_cz1.2_k0.85_j70_gauss_N5000_i132
$PY run_star_test.py $D.npz tag=truth_s0
$PY run_star_test.py ${D}_s7.npz tag=truth_s7
$PY run_star_test.py $D.npz M_bh=0 tag=mbh0_s0
$PY run_star_test.py $D.npz M_bh=1e4 tag=mbh1e4_s0
$PY run_star_test.py $D.npz M_bh=3e4 tag=mbh3e4_s0
$PY analyse_star_test.py truth_s0 seed=truth_s7 mbh=mbh0_s0,mbh1e4_s0,mbh3e4_s0 nnls=1
