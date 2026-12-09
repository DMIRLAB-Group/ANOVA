#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/run_table1_synthetic.sh
bash scripts/run_table2.sh
bash scripts/run_table3.sh
bash scripts/run_table1_semi.sh
