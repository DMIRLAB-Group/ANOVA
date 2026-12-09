#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
"${PYTHON:-python}" -B run.py --experiment selection_table2 \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --cases adj_0p0__nonadj_0p0 adj_1p0__nonadj_0p0 adj_0p0__nonadj_1p0 adj_1p0__nonadj_1p0 \
  --data-root "${DATA_ROOT:-data}" --output "${OUTPUT_DIR:-results}" "$@"
