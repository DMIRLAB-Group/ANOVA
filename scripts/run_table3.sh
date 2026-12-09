#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
"${PYTHON:-python}" -B run.py --experiment table3 \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --cases rho_0p0 rho_0p4 rho_0p7 rho_0p85 rho_0p9 \
  --data-root "${DATA_ROOT:-data}" --output "${OUTPUT_DIR:-results}" "$@"
