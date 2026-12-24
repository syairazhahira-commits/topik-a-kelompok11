"""Benchmark GPU (CuPy) untuk FFT dan korelasi. Jalankan di Google Colab dari folder proyek:
    python bench/gpu_bench.py
Waktu kirim (CPU ke GPU), hitung (kernel), dan ambil (GPU ke CPU) dicatat terpisah dengan CUDA event.
"""
import csv
import subprocess
import sys
from pathlib import Path

import cupy as cp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gpu_kernels import korelasi_gpu

DATA = ROOT / "data/verified/topik_a/iq_stream_10M_complex64.npy"
HASIL = ROOT / "results/gpu_topik_a.csv"
LINGKUNGAN = ROOT / "results/lingkungan_gpu.txt"
UKURAN = [10**4, 10**5, 10**6, 10**7]
ULANG = 5

_rng = np.random.default_rng(2026)
TEMPLATE = (_rng.normal(size=128) + 1j * _rng.normal(size=128)).astype(np.complex64)


def ukur(fungsi, *args):
    """Mengembalikan (waktu_detik, hasil) memakai CUDA event."""
    awal, akhir = cp.cuda.Event(), cp.cuda.Event()
    awal.record()
    hasil = fungsi(*args)
    akhir.record()
    akhir.synchronize()
    return cp.cuda.get_elapsed_time(awal, akhir) / 1000.0, hasil


def satu_putaran(x, hitung, ref):
    """Kirim -> hitung -> ambil. Mengembalikan (kirim, hitung, ambil, error_relatif)."""
    t_kirim, xg = ukur(cp.asarray, x)
    t_hitung, yg = ukur(hitung, xg)
    t_ambil, yc = ukur(cp.asnumpy, yg)
    err = np.linalg.norm(ref - yc.astype(np.complex128)) / np.linalg.norm(ref)
    return t_kirim, t_hitung, t_ambil, err


def catat_lingkungan():
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True).stdout.strip()
    LINGKUNGAN.parent.mkdir(parents=True, exist_ok=True)
    with open(LINGKUNGAN, "w", encoding="utf-8") as f:
        f.write(f"gpu (name, driver): {gpu}\n")
        f.write(f"cupy {cp.__version__}\n")


def main():
    catat_lingkungan()
    h_gpu = cp.asarray(TEMPLATE)          # template dikirim sekali, di luar pengukuran
    stream = np.load(DATA, mmap_mode="r")
    HASIL.parent.mkdir(parents=True, exist_ok=True)
    with open(HASIL, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pendekatan", "N", "run", "fase", "kirim_s", "hitung_s", "ambil_s", "error_rel"])
        for N in UKURAN:
            x = np.array(stream[:N])
            ref_fft = np.fft.fft(x.astype(np.complex128))
            ref_kor = np.correlate(x.astype(np.complex128), TEMPLATE.astype(np.complex128), mode="valid")
            uji = [
                ("gpu_fft", cp.fft.fft, ref_fft),
                ("gpu_korelasi", lambda xg: korelasi_gpu(xg, h_gpu), ref_kor),
            ]
            for nama, hitung, ref in uji:
                k, h, a, e = satu_putaran(x, hitung, ref)        # warm-up: plan cuFFT / kompilasi kernel
                w.writerow([nama, N, 0, "warmup", k, h, a, e])
                for run in range(1, ULANG + 1):
                    k, h, a, e = satu_putaran(x, hitung, ref)
                    w.writerow([nama, N, run, "inti", k, h, a, e])
            print("selesai N =", N, flush=True)
    print("tersimpan:", HASIL)


if __name__ == "__main__":
    main()
