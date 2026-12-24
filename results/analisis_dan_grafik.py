"""Analisis dan grafik dari CSV mentah. Jalankan dari folder proyek:
    python results/analisis_dan_grafik.py
Membaca : results/cpu_topik_a.csv, results/gpu_topik_a.csv
Menulis : results/ringkasan_cpu.csv, results/ringkasan_gpu.csv, dan file PNG di results/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
cpu = pd.read_csv(R / "cpu_topik_a.csv")
gpu = pd.read_csv(R / "gpu_topik_a.csv")


def karp_flatt(S, p):
    return (1 / S - 1 / p) / (1 - 1 / p)


# ---------- CPU: median run inti, speedup, efisiensi, Karp-Flatt ----------
inti = cpu[cpu.fase == "inti"]
med = inti.groupby(["pendekatan", "N", "p"])["waktu_s"].agg(median="median", std="std").reset_index()

baris = []
for dasar, paralel in [("fft_seq", "fft_cpu"), ("korelasi_seq", "korelasi_par")]:
    for N in sorted(med.N.unique()):
        t_abs = med[(med.pendekatan == dasar) & (med.N == N)]["median"].iloc[0]
        par = med[(med.pendekatan == paralel) & (med.N == N)].sort_values("p")
        t1 = par[par.p == 1]["median"].iloc[0]
        for _, r in par.iterrows():
            p = int(r["p"])
            S_rel = t1 / r["median"]
            baris.append({
                "pendekatan": paralel, "N": int(N), "p": p,
                "median_s": r["median"], "std_s": r["std"],
                "S_absolut": t_abs / r["median"],
                "S_relatif": S_rel,
                "E_relatif": S_rel / p,
                "karp_flatt": karp_flatt(S_rel, p) if p > 1 else np.nan,
            })
ringkas_cpu = pd.DataFrame(baris)
ringkas_cpu.to_csv(R / "ringkasan_cpu.csv", index=False)
print("=== CPU: S(p), E(p), Karp-Flatt ===")
print(ringkas_cpu.round(4).to_string(index=False))

# ---------- GPU: median per N ----------
g = gpu[gpu.fase == "inti"].copy()
g["total_s"] = g.kirim_s + g.hitung_s + g.ambil_s
gm = g.groupby(["pendekatan", "N"]).agg(
    kirim=("kirim_s", "median"), hitung=("hitung_s", "median"),
    ambil=("ambil_s", "median"), total=("total_s", "median"),
    error_maks=("error_rel", "max"), jumlah_run=("run", "count"),
).reset_index()
gm.to_csv(R / "ringkasan_gpu.csv", index=False)
print("\n=== GPU: median per N (detik) ===")
print(gm.to_string(index=False))

# ---------- Titik impas: N terkecil saat GPU lebih cepat dari CPU terbaik ----------
pasangan = {"gpu_fft": ["fft_seq", "fft_cpu"], "gpu_korelasi": ["korelasi_seq", "korelasi_par"]}
print("\n=== Titik impas ===")
for gp, cpu_nama in pasangan.items():
    sub = gm[gm.pendekatan == gp].sort_values("N")
    for label, kolom in [("dengan transfer", "total"), ("tanpa transfer", "hitung")]:
        impas = "belum terjadi di rentang ukuran ini"
        for _, r in sub.iterrows():
            best = med[med.pendekatan.isin(cpu_nama) & (med.N == r["N"])]["median"].min()
            if r[kolom] < best:
                impas = int(r["N"])
                break
        print(f"{gp:13s} {label:16s}: {impas}")


# ---------- Grafik ----------
def grafik_waktu(gp, cpu_nama, judul, namafile):
    fig, ax = plt.subplots(figsize=(7, 5))
    for nama in cpu_nama:
        for p, sub in med[med.pendekatan == nama].groupby("p"):
            sub = sub.sort_values("N")
            ax.loglog(sub.N, sub["median"], marker="o", label=f"CPU {nama}, p={p}")
    s = gm[gm.pendekatan == gp].sort_values("N")
    ax.loglog(s.N, s.total, marker="s", ls="--", color="k", label=f"{gp} (dengan transfer)")
    ax.loglog(s.N, s.hitung, marker="^", ls=":", color="gray", label=f"{gp} (kernel saja)")
    ax.set_xlabel("Ukuran sinyal N (sampel)")
    ax.set_ylabel("Waktu median (detik)")
    ax.set_title(judul)
    ax.grid(True, which="both", ls=":")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R / namafile, dpi=150)
    plt.close(fig)


grafik_waktu("gpu_fft", ["fft_seq", "fft_cpu"], "FFT: CPU vs GPU", "waktu_fft.png")
grafik_waktu("gpu_korelasi", ["korelasi_seq", "korelasi_par"], "Korelasi: CPU vs GPU", "waktu_korelasi.png")

fig, ax = plt.subplots(figsize=(6, 5))
N_besar = ringkas_cpu.N.max()
for nama in ["fft_cpu", "korelasi_par"]:
    s = ringkas_cpu[(ringkas_cpu.pendekatan == nama) & (ringkas_cpu.N == N_besar)].sort_values("p")
    ax.plot(s.p, s.S_relatif, marker="o", label=f"{nama} (N={N_besar})")
p_max = ringkas_cpu.p.max()
ax.plot([1, p_max], [1, p_max], "k:", label="ideal")
ax.set_xlabel("Jumlah thread p")
ax.set_ylabel("Speedup relatif S(p)")
ax.set_title("Strong scaling CPU")
ax.grid(True, ls=":")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(R / "speedup_cpu.png", dpi=150)
plt.close(fig)
print("\nGrafik tersimpan: waktu_fft.png, waktu_korelasi.png, speedup_cpu.png")
