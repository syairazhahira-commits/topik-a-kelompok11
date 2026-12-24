"""Uji penyebab: apakah scipy.fft dengan workers mempercepat satu FFT panjang, atau banyak FFT pendek?

Jalankan dari folder proyek di laptop:
    python bench/fft_batch.py
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import time
from pathlib import Path

import numpy as np
import scipy.fft as sfft

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/verified/topik_a/iq_stream_10M_complex64.npy"
N = 10_000_000
PANJANG_BATCH = 10_000        # 1000 transformasi, masing-masing 10.000 sampel (1000 x 10000 = 10^7)
ULANG = 5


def median_waktu(fungsi):
    fungsi()                  # warm-up, tidak dihitung
    t = []
    for _ in range(ULANG):
        t0 = time.perf_counter()
        fungsi()
        t.append(time.perf_counter() - t0)
    return float(np.median(t))


def main():
    x = np.array(np.load(DATA, mmap_mode="r")[:N])
    xb = x.reshape(-1, PANJANG_BATCH)

    print("p | 1 FFT panjang 10^7        | 1000 FFT panjang 10^4")
    dasar1 = dasar2 = None
    for p in [1, 2, 4, 8]:
        t1 = median_waktu(lambda: sfft.fft(x, workers=p))
        t2 = median_waktu(lambda: sfft.fft(xb, axis=1, workers=p))
        if p == 1:
            dasar1, dasar2 = t1, t2
        print(f"{p} | {t1:8.4f} s  S={dasar1 / t1:5.2f} | {t2:8.4f} s  S={dasar2 / t2:5.2f}")


if __name__ == "__main__":
    main()
