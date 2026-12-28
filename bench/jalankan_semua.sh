#!/usr/bin/env bash
# Menjalankan seluruh eksperimen CPU dan analisis dengan SATU perintah.
# GPU dijalankan terpisah di Google Colab (bench/gpu_bench.py), karena laptop tidak punya GPU.
#
# Pemakaian (dari folder proyek):
#   bash bench/jalankan_semua.sh "dengan charger, mode Best Performance"
set -euo pipefail
cd "$(dirname "$0")/.."
KONDISI="${1:-tidak dicatat}"
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi

python data/download_verified_datasets.py verify --topik A
python -m pytest tests/ -q
python bench/cpu_bench.py --p 1,2,4,8 --kondisi "$KONDISI"
python bench/memori.py --p 1,2,4,8
python results/analisis_dan_grafik.py
