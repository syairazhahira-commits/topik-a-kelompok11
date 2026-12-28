"""Menjalankan satu operasi lalu keluar. Dipanggil oleh bench/memori.py agar memori tiap konfigurasi terukur di proses terpisah.
Jangan dijalankan langsung. Contoh pemanggilan oleh memori.py: _jalankan_satu.py korelasi_par 10000000 8
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

from pathlib import Path

import numba
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rf_kernels import fft_cpu, fft_seq, korelasi_par, korelasi_seq

pendekatan, N, p = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
stream = np.load(ROOT / "data/verified/topik_a/iq_stream_10M_complex64.npy", mmap_mode="r")
x = np.array(stream[:N])
_rng = np.random.default_rng(2026)
TEMPLATE = (_rng.normal(size=128) + 1j * _rng.normal(size=128)).astype(np.complex64)

print("BASELINE", psutil.Process().memory_info().rss, flush=True)
numba.set_num_threads(p)
if pendekatan == "fft_seq":
    fft_seq(x)
elif pendekatan == "fft_numpy":
    np.fft.fft(x)
elif pendekatan == "fft_cpu":
    fft_cpu(x, p)
elif pendekatan == "korelasi_seq":
    korelasi_seq(x, TEMPLATE)
elif pendekatan == "korelasi_par":
    korelasi_par(x, TEMPLATE)
else:
    raise SystemExit(f"pendekatan tidak dikenal: {pendekatan}")
