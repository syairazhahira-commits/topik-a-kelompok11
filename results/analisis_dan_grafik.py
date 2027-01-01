"""Analisis dan grafik dari CSV mentah. SATU perintah untuk semua angka di paper:

    python results/analisis_dan_grafik.py
    python results/analisis_dan_grafik.py --tanpa-charger results/cpu_laptop_run2_tanpa_charger.csv

Membaca : results/cpu_topik_a.csv, results/gpu_topik_a.csv, results/memori_topik_a.csv (opsional)
Menulis : results/ringkasan_cpu.csv, results/ringkasan_gpu.csv, results/angka_turunan.txt, dan tiga PNG.
Semua angka di angka_turunan.txt dihitung dari CSV, bukan ditulis tangan.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--tanpa-charger", default=None, help="CSV CPU dari run tanpa charger, untuk selisih daya")
args = ap.parse_args()


def koma(x, d=2):
    """Format angka gaya Indonesia (koma sebagai pemisah desimal)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:.{d}f}".replace(".", ",")


cpu_all = pd.read_csv(R / "cpu_topik_a.csv")
gpu_all = pd.read_csv(R / "gpu_topik_a.csv")
mem_path = R / "memori_topik_a.csv"
mem = pd.read_csv(mem_path) if mem_path.exists() else None

inti = cpu_all[cpu_all.fase == "inti"]
med = (inti.groupby(["pendekatan", "N", "p"])["waktu_s"]
           .agg(median="median", mean="mean", std="std", n="count").reset_index())
Ns = sorted(med.N.unique())
N_MAX = max(Ns)
P_LIST = sorted(med[med.pendekatan == "korelasi_par"].p.unique())

BASE = {"fft": ["fft_seq", "fft_numpy"], "korelasi": ["korelasi_seq"]}
PAR = {"fft": "fft_cpu", "korelasi": "korelasi_par"}


def nilai(pendekatan, N, p=1, kol="median"):
    s = med[(med.pendekatan == pendekatan) & (med.N == N) & (med.p == p)][kol]
    return float(s.iloc[0]) if len(s) else float("nan")


def karp_flatt(S, p):
    return (1 / S - 1 / p) / (1 - 1 / p)


def cpu_terbaik(fam, N):
    nama = BASE[fam] + [PAR[fam]]
    v = med[(med.pendekatan.isin(nama)) & (med.N == N)]["median"]
    return float(v.min())


# ---------- ringkasan CPU: speedup relatif, absolut, efisiensi, Karp-Flatt ----------
baris = []
for fam in ["fft", "korelasi"]:
    for N in Ns:
        t1 = nilai(PAR[fam], N, 1)
        for p in P_LIST:
            tp = nilai(PAR[fam], N, p)
            r = {"keluarga": fam, "N": N, "p": p, "median_s": tp,
                 "mean_s": nilai(PAR[fam], N, p, "mean"), "std_s": nilai(PAR[fam], N, p, "std")}
            S = t1 / tp
            r["S_relatif"] = S
            r["E"] = S / p
            r["karp_flatt"] = karp_flatt(S, p) if p > 1 else np.nan
            for nama in BASE[fam]:
                r[f"S_absolut_{nama}"] = nilai(nama, N, 1) / tp
            baris.append(r)
ringkas_cpu = pd.DataFrame(baris)
ringkas_cpu.to_csv(R / "ringkasan_cpu.csv", index=False)

# ---------- ringkasan GPU: median, total, error, warm-up ----------
g = gpu_all[gpu_all.fase == "inti"].copy()
g["total_s"] = g.kirim_s + g.hitung_s + g.ambil_s
gm = g.groupby(["pendekatan", "N"]).agg(
    kirim=("kirim_s", "median"), hitung=("hitung_s", "median"), ambil=("ambil_s", "median"),
    total=("total_s", "median"), total_rata=("total_s", "mean"), total_sd=("total_s", "std"),
    error_maks=("error_rel", "max"), jumlah_run=("run", "count")).reset_index()
wu = gpu_all[gpu_all.fase == "warmup"][["pendekatan", "N", "kirim_s", "hitung_s", "ambil_s"]]
wu = wu.rename(columns={"kirim_s": "warm_kirim", "hitung_s": "warm_hitung", "ambil_s": "warm_ambil"})
gm = gm.merge(wu, on=["pendekatan", "N"], how="left")
gm.to_csv(R / "ringkasan_gpu.csv", index=False)


def gpu(pendekatan, N, kol):
    s = gm[(gm.pendekatan == pendekatan) & (gm.N == N)][kol]
    return float(s.iloc[0]) if len(s) else float("nan")


def titik_impas(fam, kol):
    for N in Ns:
        if gpu(f"gpu_{fam}", N, kol) < cpu_terbaik(fam, N):
            return N
    return None


BE = {("fft", "total"): titik_impas("fft", "total"), ("fft", "hitung"): titik_impas("fft", "hitung"),
      ("korelasi", "total"): titik_impas("korelasi", "total"), ("korelasi", "hitung"): titik_impas("korelasi", "hitung")}

# ---------- angka turunan: semua angka di paper dihitung di sini ----------
out = []
def tulis(s=""):
    out.append(s)

tulis(f"ANGKA TURUNAN (dihasilkan otomatis dari CSV; ukuran terbesar N = {N_MAX:,})".replace(",", "."))
tulis("=" * 70)

tulis("\n1. Speedup korelasi CPU pada N terbesar")
tulis(f"   baseline absolut korelasi_seq: {koma(nilai('korelasi_seq', N_MAX), 3)} detik")
for p in P_LIST:
    r = ringkas_cpu[(ringkas_cpu.keluarga == "korelasi") & (ringkas_cpu.N == N_MAX) & (ringkas_cpu.p == p)].iloc[0]
    tulis(f"   p={p}: median {koma(r.median_s, 4)} s, rata-rata {koma(r.mean_s, 4)} ± {koma(r.std_s, 4)} s, "
          f"S rel {koma(r.S_relatif)}, S abs {koma(r['S_absolut_korelasi_seq'])}, E {koma(r.E)}")

tulis("\n2. Model Amdahl dengan f = median(e pada 2 dan 4 thread) per N")
for N in Ns:
    e = ringkas_cpu[(ringkas_cpu.keluarga == "korelasi") & (ringkas_cpu.N == N) & (ringkas_cpu.p.isin([2, 4]))]["karp_flatt"].dropna()
    if e.empty:
        continue
    if not ((e >= 0) & (e <= 1)).all():
        tulis(f"   N={N:>10,}: TIDAK VALID (nilai e = {', '.join(koma(v, 2) for v in e)} di luar 0-1). "
              f"Data tidak stabil, ulangi pengukuran.".replace(",", "."))
        continue
    f = float(np.median(e))
    p8 = 8 if 8 in P_LIST else max(P_LIST)
    pred = 1 / (f + (1 - f) / p8)
    meas = float(ringkas_cpu[(ringkas_cpu.keluarga == "korelasi") & (ringkas_cpu.N == N) & (ringkas_cpu.p == p8)]["S_relatif"].iloc[0])
    tulis(f"   N={N:>10,}: f = {koma(f, 3)}, prediksi S({p8}) = {koma(pred)}, terukur = {koma(meas)}".replace(",", "."))

tulis("\n3. Rasio GPU terhadap CPU terbaik (korelasi dan FFT)")
for fam in ["korelasi", "fft"]:
    for N in Ns:
        cb = cpu_terbaik(fam, N)
        tot, ker = gpu(f"gpu_{fam}", N, "total"), gpu(f"gpu_{fam}", N, "hitung")
        if np.isnan(tot):
            continue
        tulis(f"   {fam:8s} N={N:>10,}: CPU terbaik {koma(cb*1000, 3)} ms, GPU total {koma(tot*1000, 3)} ms "
              f"(rasio {koma(cb/tot, 1)}x), GPU kernel (rasio {koma(cb/ker, 1)}x)".replace(",", "."))

tulis("\n4. Bandwidth efektif transfer pada N terbesar (bytes = N x 8, GB = 1e9)")
for fam in ["fft", "korelasi"]:
    b = N_MAX * 8
    k, a = gpu(f"gpu_{fam}", N_MAX, "kirim"), gpu(f"gpu_{fam}", N_MAX, "ambil")
    if not np.isnan(k):
        tulis(f"   {fam}: kirim {koma(b / k / 1e9, 2)} GB/s, ambil {koma(b / a / 1e9, 2)} GB/s")

tulis("\n5. Throughput: blok per detik pada N terbesar")
for fam in ["korelasi", "fft"]:
    tot = gpu(f"gpu_{fam}", N_MAX, "total")
    if not np.isnan(tot):
        tulis(f"   {fam}: GPU {koma(1 / tot, 1)} blok/detik, CPU terbaik {koma(1 / cpu_terbaik(fam, N_MAX), 1)} blok/detik")

tulis("\n6. Koefisien variasi (simpangan baku / median) pada N terbesar")
cv_bermasalah = []
for nama, pl in [("korelasi_par", P_LIST), ("fft_cpu", [min(P_LIST), max(P_LIST)])]:
    for p in pl:
        m = nilai(nama, N_MAX, p); s_ = nilai(nama, N_MAX, p, "std")
        cv = 100 * s_ / m
        tulis(f"   {nama} p={p}: {koma(cv, 1)} %")
        if cv > 10:
            cv_bermasalah.append(f"{nama} p={p} ({koma(cv, 1)} %)")
if cv_bermasalah:
    tulis("   PERINGATAN: koefisien variasi di atas 10 % pada " + ", ".join(cv_bermasalah) +
          ". Pengukuran tidak stabil. Tutup aplikasi latar belakang dan ulangi bagian CPU.")

tulis("\n7. Titik impas (N terkecil saat GPU lebih cepat dari CPU terbaik)")
for (fam, kol), n in BE.items():
    lab = "GPU total (dengan transfer)" if kol == "total" else "GPU kernel saja"
    tulis(f"   {fam:8s} {lab:30s}: {n if n is not None else 'belum terjadi di rentang ini'}")

tulis("\n8. Waktu pemanasan GPU (panggilan pertama, dicatat terpisah dari median)")
for fam in ["fft", "korelasi"]:
    for N in Ns:
        wh = gpu(f"gpu_{fam}", N, "warm_hitung"); h = gpu(f"gpu_{fam}", N, "hitung")
        if not np.isnan(wh):
            tulis(f"   {fam:8s} N={N:>10,}: tahap hitung pertama {koma(wh*1000, 2)} ms (pemakaian biasa {koma(h*1000, 3)} ms)".replace(",", "."))

if mem is not None:
    tulis("\n9. Profil memori (puncak RSS, median dari pengulangan)")
    for _, r in mem[mem.N == N_MAX].iterrows():
        tulis(f"   {r.pendekatan:12s} p={int(r.p)}: puncak {koma(r.rss_puncak_mb, 1)} MB, kenaikan {koma(r.kenaikan_mb, 1)} MB")

if args.tanpa_charger:
    tc = pd.read_csv(args.tanpa_charger)
    tc = tc[tc.fase == "inti"]
    m_tc = tc[(tc.pendekatan == "korelasi_par") & (tc.N == N_MAX) & (tc.p == 1)]["waktu_s"].median()
    m_c = nilai("korelasi_par", N_MAX, 1)
    tulis("\n10. Pengaruh charger (korelasi 1 thread, N terbesar)")
    tulis(f"   tanpa charger {koma(m_tc, 3)} s, dengan charger {koma(m_c, 3)} s, selisih {koma(100 * (m_tc - m_c) / m_c, 1)} %")

teks = "\n".join(out)
(R / "angka_turunan.txt").write_text(teks + "\n", encoding="utf-8")
print(teks)

# ---------- grafik ----------
def grafik_waktu(fam, gp, judul, nama_file):
    fig, ax = plt.subplots(figsize=(7, 5))
    for nama in BASE[fam]:
        s = med[med.pendekatan == nama].sort_values("N")
        ax.loglog(s.N, s["median"], marker="o", label=f"CPU sekuensial ({nama})")
    for p in P_LIST:
        s = med[(med.pendekatan == PAR[fam]) & (med.p == p)].sort_values("N")
        ax.loglog(s.N, s["median"], marker="o", label=f"CPU paralel, p = {p}")
    s = gm[gm.pendekatan == gp].sort_values("N")
    ax.loglog(s.N, s.total, marker="s", ls="--", color="k", label="GPU dengan transfer")
    ax.loglog(s.N, s.hitung, marker="^", ls=":", color="gray", label="GPU kernel saja")
    n_be = BE[(fam, "total")]
    if n_be is not None:
        ax.axvline(n_be, color="red", ls="-.", lw=1.2)
        ax.text(n_be, ax.get_ylim()[1], f" titik impas\n N = {n_be:,}".replace(",", "."),
                color="red", fontsize=8, va="top")
    ax.set_xlabel("Ukuran sinyal N (sampel)")
    ax.set_ylabel("Waktu median (detik)")
    ax.set_title(judul)
    ax.grid(True, which="both", ls=":")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R / nama_file, dpi=150)
    plt.close(fig)


grafik_waktu("korelasi", "gpu_korelasi", "Korelasi: CPU vs GPU", "waktu_korelasi.png")
grafik_waktu("fft", "gpu_fft", "FFT: CPU vs GPU", "waktu_fft.png")

fig, ax = plt.subplots(figsize=(6, 5))
for fam, label in [("korelasi", "Korelasi"), ("fft", "FFT")]:
    s = ringkas_cpu[(ringkas_cpu.keluarga == fam) & (ringkas_cpu.N == N_MAX)].sort_values("p")
    ax.plot(s.p, s.S_relatif, marker="o", label=f"{label} (terukur)")
f_k = ringkas_cpu[(ringkas_cpu.keluarga == "korelasi") & (ringkas_cpu.N == N_MAX) & (ringkas_cpu.p.isin([2, 4]))]["karp_flatt"]
if not f_k.isna().all():
    f = float(np.nanmedian(f_k))
    pp = np.array(P_LIST, dtype=float)
    ax.plot(pp, 1 / (f + (1 - f) / pp), ls="--", color="gray", label=f"Amdahl, f = {koma(f, 2)}")
ax.plot([1, max(P_LIST)], [1, max(P_LIST)], "k:", label="ideal")
ax.set_xlabel("Jumlah thread p")
ax.set_ylabel("Speedup relatif S(p)")
ax.set_title(f"Speedup CPU (N = {N_MAX:,})".replace(",", "."))
ax.grid(True, ls=":")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(R / "speedup_cpu.png", dpi=150)
plt.close(fig)
print("\nFile dibuat: angka_turunan.txt, ringkasan_cpu.csv, ringkasan_gpu.csv, waktu_korelasi.png, waktu_fft.png, speedup_cpu.png")
