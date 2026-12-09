#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
"${PYTHON:-python}" -B run.py --experiment stress \
  --seeds 15401 15402 15403 15404 15405 15406 15407 15408 15409 15410 \
  --cases stress_0p0 stress_0p4 stress_0p7 stress_0p9 stress_0p98 \
  --data-root "${DATA_ROOT:-data}" --output "${OUTPUT_DIR:-results}" "$@"
