#!/usr/bin/env bash
# Run the whole study in order.
#   bash run_all.sh           full settings (PINN trainings take ~30-45 min each on a 2-core CPU)
#   bash run_all.sh --quick   few PINN iterations (~6 min on a 2-core CPU); writes to ./quick_run/
#                             unless KIRSCH_OUT is set, so committed results stay untouched
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
QUICK=""
if [[ "${1:-}" == "--quick" ]]; then
  QUICK="--quick"
  export KIRSCH_OUT="${KIRSCH_OUT:-$PWD/quick_run}"
  echo "Quick mode: outputs in $KIRSCH_OUT"
fi
run() { echo; echo "=== $*"; "$PY" "$@"; }

run scripts/00_problem_figure.py
run scripts/01_exact_checks.py
run scripts/02_fea_convergence.py
run scripts/03_pinn_forward.py $QUICK
run scripts/04a_inverse_pinn.py $QUICK
run scripts/04b_inverse_fea.py
run scripts/05_summary_case1.py
run scripts/06_field_maps.py
run scripts/10_case2_reference.py
run scripts/11_case2_fea.py
run scripts/12_case2_pinn.py --mode pinn $QUICK
run scripts/12_case2_pinn.py --mode data $QUICK
run scripts/13_case2_summary.py
