"""Profil memori: puncak penggunaan RAM (RSS) tiap konfigurasi, diukur dari proses terpisah.

Jalankan dari folder proyek:
    python bench/memori.py                    # default ukuran dan p
    python bench/memori.py --ukuran 10000,100000 --p 1,2 --ulang 1   # uji cepat

Catatan: puncak RSS mencakup Python, numpy, dan kompilasi JIT Numba pada panggilan pertama.
Pengambilan sampel tiap 5 ms, sehingga lonjakan yang sangat singkat bisa terlewat.
"""
import argparse
import csv
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
SKRIP = ROOT / "bench/_jalankan_satu.py"
HASIL = ROOT / "results/memori_topik_a.csv"


def jalankan(pendekatan, N, p):
    proc = subprocess.Popen([sys.executable, str(SKRIP), pendekatan, str(N), str(p)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ps = psutil.Process(proc.pid)
    puncak, awal = 0, None
    while proc.poll() is None:
        try:
            puncak = max(puncak, ps.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.005)
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"{pendekatan} N={N} p={p} gagal:\n{err}")
    for baris in out.splitlines():
        if baris.startswith("BASELINE "):
            awal = int(baris.split()[1])
    return awal, puncak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", default="1,2,4,8")
    ap.add_argument("--ukuran", default="10000,100000,1000000,10000000")
    ap.add_argument("--ulang", type=int, default=3, help="jumlah pengulangan, dihitung median")
    args = ap.parse_args()
    P = [int(x) for x in args.p.split(",")]
    UKURAN = [int(x) for x in args.ukuran.split(",")]
    konfigurasi = [("fft_seq", 1), ("fft_numpy", 1)] + [("fft_cpu", p) for p in P] \
        + [("korelasi_seq", 1)] + [("korelasi_par", p) for p in P]

    HASIL.parent.mkdir(parents=True, exist_ok=True)
    with open(HASIL, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pendekatan", "N", "p", "rss_awal_mb", "rss_puncak_mb", "kenaikan_mb"])
        for N in UKURAN:
            for nama, p in konfigurasi:
                awal_list, puncak_list = [], []
                for _ in range(args.ulang):
                    awal, puncak = jalankan(nama, N, p)
                    awal_list.append(awal); puncak_list.append(puncak)
                awal_mb = statistics.median(awal_list) / 1e6
                puncak_mb = statistics.median(puncak_list) / 1e6
                w.writerow([nama, N, p, round(awal_mb, 1), round(puncak_mb, 1), round(puncak_mb - awal_mb, 1)])
                print(f"N={N:>10} {nama:12s} p={p}  puncak={puncak_mb:8.1f} MB", flush=True)
    print("tersimpan:", HASIL)


if __name__ == "__main__":
    main()
