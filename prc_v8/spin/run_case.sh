#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python solve.py "$1"
case "$1" in
onlyH|pauli) ;;
*) python combine.py "$1" ;;
esac
python polar.py "$1"
