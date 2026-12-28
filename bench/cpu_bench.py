"""Benchmark CPU untuk FFT dan korelasi: sekuensial vs paralel.

Jalankan dari folder proyek:
    python bench/cpu_bench.py               # p = 1, 2 (cocok untuk Colab yang punya 2 core)
    python bench/cpu_bench.py --p 1,2,4,8   # di laptop
"""
import os

# Kunci thread BLAS/OpenMP sebelum numpy diimpor (TOR Bagian 4, butir 2).
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numba
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rf_kernels import fft_cpu, fft_seq, korelasi_par, korelasi_seq

DATA = ROOT / "data/verified/topik_a/iq_stream_10M_complex64.npy"
HASIL = ROOT / "results/cpu_topik_a.csv"
LINGKUNGAN = ROOT / "results/lingkungan_cpu.txt"

_rng = np.random.default_rng(2026)
TEMPLATE = (_rng.normal(size=128) + 1j * _rng.normal(size=128)).astype(np.complex64)


def catat(w, pendekatan, N, p, fungsi, *args, ulang):
    t0 = time.perf_counter()
    fungsi(*args)                                   # panggilan pertama: warm-up / kompilasi
    w.writerow([pendekatan, N, p, 0, "warmup", time.perf_counter() - t0])
    for run in range(1, ulang + 1):
        t0 = time.perf_counter()
        fungsi(*args)
        w.writerow([pendekatan, N, p, run, "inti", time.perf_counter() - t0])


def catat_lingkungan(p_list, kondisi):
    cpu = "tidak diketahui"
    try:
        for baris in Path("/proc/cpuinfo").read_text().splitlines():
            if baris.startswith("model name"):
                cpu = baris.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    LINGKUNGAN.parent.mkdir(parents=True, exist_ok=True)
    with open(LINGKUNGAN, "w", encoding="utf-8") as f:
        f.write(f"waktu: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"python: {platform.python_version()} (GIL aktif: {gil})\n")
        f.write(f"os: {platform.platform()}\n")
        f.write(f"cpu: {cpu}\n")
        f.write(f"core logis: {os.cpu_count()}\n")
        f.write(f"numpy {np.__version__}, scipy {scipy.__version__}, numba {numba.__version__}\n")
        f.write(f"p yang diuji: {p_list}\n")
        f.write(f"kondisi daya dan performa: {kondisi}\n")
        f.write("thermal throttling: tidak dipantau\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", default="1,2", help="daftar jumlah thread, mis. 1,2,4,8")
    ap.add_argument("--ukuran", default="10000,100000,1000000,10000000")
    ap.add_argument("--ulang", type=int, default=5)
    ap.add_argument("--kondisi", default="tidak dicatat", help="contoh: dengan charger, mode Best Performance")
    args = ap.parse_args()
    P = [int(x) for x in args.p.split(",")]
    UKURAN = [int(x) for x in args.ukuran.split(",")]

    catat_lingkungan(P, args.kondisi)
    stream = np.load(DATA, mmap_mode="r")
    HASIL.parent.mkdir(parents=True, exist_ok=True)
    with open(HASIL, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pendekatan", "N", "p", "run", "fase", "waktu_s"])
        for N in UKURAN:
            x = np.array(stream[:N])
            catat(w, "fft_seq", N, 1, fft_seq, x, ulang=args.ulang)
            catat(w, "fft_numpy", N, 1, np.fft.fft, x, ulang=args.ulang)
            for p in P:
                catat(w, "fft_cpu", N, p, fft_cpu, x, p, ulang=args.ulang)
            catat(w, "korelasi_seq", N, 1, korelasi_seq, x, TEMPLATE, ulang=args.ulang)
            for p in P:
                numba.set_num_threads(p)
                catat(w, "korelasi_par", N, p, korelasi_par, x, TEMPLATE, ulang=args.ulang)
            print("selesai N =", N, flush=True)
    print("tersimpan:", HASIL)


if __name__ == "__main__":
    main()
