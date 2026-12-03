#!/bin/sh
# Reproduces all tables and figures of the article (about 1.5 hours on two cores).
set -e
cd "$(dirname "$0")"
python3 exp0_convolution.py                # Table 2
python3 exp1_validation.py                 # Figure 1
python3 exp2_linear.py                     # Table 1, Figure 2
python3 exp2b_initial.py                   # Table 3
python3 exp6_composite.py                  # Table 4
python3 exp4_timing.py                     # Figure 3
python3 exp7_compatible.py 0.3 0.5 0.7     # Table 5
for s in 0.3 0.5 0.7; do
  python3 exp8_compatible_long.py $s       # Table 6, Figure 4
done
python3 exp9_sigma09_compatible.py         # Table 6, Figure 4 (sigma = 0.9)
python3 make_figures.py validation linear timing nonlinear
