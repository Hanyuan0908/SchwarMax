#!/bin/bash
# One heavy JAX job at a time (laptop RAM: three in parallel swapped 21 GB on 2026-10-28). Waits for
# run_seeds_sym.sh, then the AIC analysis of every library not yet in aic_sym.json, then the 10-fold CV check.
cd "$(dirname "$0")"
while pgrep -f run_seeds_sym.sh > /dev/null; do sleep 60; done
export MEM_LIMIT_GB=${MEM_LIMIT_GB:-12}
PY=${PY:-$HOME/miniforge3/envs/astro312/bin/python}
echo "AIC queue started $(date)"
$PY analyse_aic.py sym_mbh0_s0 lam=100
$PY analyse_aic.py sym_mbh1e4_s0,sym_mbh3e4_s0,sym_mbh1e4_s7,sym_mbh3e4_s7,sym_truth_s1,sym_mbh1e4_s1,sym_mbh3e4_s1,sym_truth_s2,sym_mbh1e4_s2,sym_mbh3e4_s2 lam=1,100
$PY meff_cv_check.py K=10
echo "AIC queue finished $(date)"
