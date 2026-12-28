# Topik A: Akselerasi Pemrosesan Sinyal RF (CPU Multi-core vs GPU)

**Kelompok 11**

- Alisha Zhahira Zulfis (2411511015)
- Dwi Sonnia Rahmadani (2411511017)
- Khalisah Iori Syakirah (2411511019)

## Ringkasan

Repositori ini berisi kode, data pembentuk, hasil pengukuran, dan skrip analisis untuk membandingkan FFT dan korelasi (matched filter) pada sinyal I/Q complex64. Pembandingnya adalah CPU dengan 1, 2, 4, dan 8 thread, serta GPU Tesla T4.

## Data

- Data dibuat sendiri dengan `data/download_verified_datasets.py freeze --topik A` (skrip v2.0.0, seed 2026), sesuai izin dosen.
- Data utama adalah sinyal sintetis. Frame RadioML 2016.10A asli dipakai untuk uji kebenaran korelasi.
- `frames_sintetis_N2x128.npz`: 15.000 frame (5 modulasi × 6 SNR × 500 frame), bentuk (15000, 2, 128), tipe float32.
- `iq_stream_10M_complex64.npy`: 10.000.000 sampel QPSK pada SNR 10 dB, tipe complex64.
- `RML2016.10a_dict.pkl` (DeepSig RadioML 2016.10A, file asli): 220.000 frame, 11 modulasi, SNR −20 sampai 18 dB. SHA-256: b29ccc25b00d0718cd3b70ffa9158662ec83f6d9b63ffd845c7bcbe3b3096e8c. Diunduh dari situs resmi DeepSig dan dicatat dengan `freeze --radioml`.
- SHA-256 (identik di laptop dan Colab):
  - `frames_sintetis_N2x128.npz`: 72e5abb294cb38318a8cb276eacedca6cc6f6bd74b4553de07da50db642a52b1
  - `iq_stream_10M_complex64.npy`: 18691b6116bf9d87cd36403500097f6954828e0b1fa131f855d5ce2f97f01db7
- Template korelasi: 128 sampel kompleks acak, seed 2026.
- `dataset_manifest.json` resmi dari dosen belum dibandingkan, karena dosen meminta kelompok membuat paket sendiri.

## Lingkungan

**CPU (laptop, untuk seluruh benchmark CPU)**

| Komponen | Nilai |
|---|---|
| Prosesor | Intel Core i7-8550U @ 1,80 GHz, 4 core fisik, 8 thread |
| RAM | 8,00 GB |
| Sistem operasi | Windows dengan WSL2, Ubuntu 26.04 (kernel 6.18.58.1-microsoft-standard-WSL2) |
| Python | 3.14.4 (GIL aktif) |
| Pustaka | numpy 2.5.5, scipy 1.18.1, numba 0.68.1 |
| Kondisi daya | Charger tercolok, Power Mode Best Performance (Plugged in dan On battery), Energy saver nonaktif |

Thermal throttling tidak dipantau.

**GPU (Google Colab)**

| Komponen | Nilai |
|---|---|
| GPU | NVIDIA Tesla T4, driver 580.82.07, CUDA 13.0 |
| CuPy | 14.0.1 |
| Python | 3.13.18 |
| CPU Colab | Intel Xeon @ 2,00 GHz, 1 core fisik, 2 thread (tidak dipakai untuk scaling CPU) |
| RAM | 12 GiB |

Spesifikasi lengkap juga tercatat otomatis di `results/lingkungan_cpu.txt` dan `results/lingkungan_gpu.txt`.
Topologi: satu node CPU (laptop) dan satu node GPU (Google Colab). Tidak ada komunikasi antar-node. Data dibangkitkan secara identik di kedua mesin dengan skrip dan seed yang sama, sehingga tidak dipindahkan antar-mesin.

## Cara menjalankan ulang

Semua eksperimen CPU, memori, dan analisis dijalankan dengan satu perintah dari folder proyek:

```bash
bash bench/jalankan_semua.sh "dengan charger, mode Best Performance"
```

GPU dijalankan terpisah di Google Colab (`bench/gpu_bench.py`), karena laptop tidak punya GPU. Tes di laptop menghasilkan `3 passed, 1 skipped`. Di Colab, hasilnya `4 passed`.

## Hasil utama

Hasil ini berasal dari `results/cpu_topik_a.csv` (sepuluh run, dengan charger dan mode Best Performance) dan `results/gpu_topik_a.csv`. Angka berupa median, dalam detik, untuk N = 10⁷ sampel.

| Pendekatan | Waktu (s) | Speedup terhadap 1 thread |
|---|---|---|
| Korelasi CPU, 1 thread | 3,688 | 1,00 |
| Korelasi CPU, 2 thread | 2,194 | 1,68 |
| Korelasi CPU, 4 thread | 1,597 | 2,31 |
| Korelasi CPU, 8 thread | 1,340 | 2,75 |
| FFT CPU, 1 thread | 0,243 | 1,00 |
| FFT CPU, 8 thread | 0,226 | 1,08 |
| Korelasi GPU (kirim + hitung + ambil) | 0,076 | — |
| FFT GPU (kirim + hitung + ambil) | 0,056 | — |

- Titik impas: korelasi pada 10.000 sampel, FFT pada 100.000 sampel.
- Error relatif GPU maksimum 2,9 × 10⁻⁷ (ambang 10⁻⁴).
- Statistik (median, rata-rata, simpangan baku) dan semua angka turunan dihasilkan oleh `results/analisis_dan_grafik.py` ke `results/angka_turunan.txt`.
- Profil memori dihasilkan oleh `bench/memori.py` ke `results/memori_topik_a.csv`.
- Waktu pemanasan (cold-start) GPU ada di baris `warmup` pada `results/gpu_topik_a.csv`, dan tidak masuk median.

## Keterbatasan

- Scaling CPU di laptop hanya sampai 4 core fisik. Pengukuran 8 thread memakai hyperthreading.
- Colab hanya memiliki 1 core fisik, sehingga tidak dipakai untuk scaling CPU.
- FFT CPU dengan `scipy.fft` (argumen `workers`) tidak menunjukkan speedup di laptop ini. Uji `bench/fft_batch.py` menunjukkan thread aktif (rasio CPU terhadap waktu sekitar 5,5 pada 8 worker), tetapi waktu tidak turun. Penyebabnya belum diidentifikasi.
- Variasi antar-run cukup besar. Korelasi CPU 1 thread pada N = 10⁷ tercatat 4,71 detik (run 1), 5,09 detik (run 2, tanpa charger), dan 3,74 detik (run 3, dengan charger). Kondisi daya run 1 tidak tercatat. Run 1 dan run 2 disimpan sebagai `results/cpu_laptop_run1.csv` dan `results/cpu_laptop_run2_tanpa_charger.csv`, dan tidak dipakai sebagai hasil utama.
- Uji kebenaran korelasi pada RadioML asli sudah dilakukan, dengan satu frame dari masing-masing 5 kombinasi modulasi dan SNR. Benchmark kinerja dan akurasi deteksi pada RadioML belum dilakukan.
- Perbandingan dilakukan lintas mesin (CPU laptop, GPU Colab). Spesifikasi kedua mesin dilaporkan di atas.
- Versi Python berbeda: 3.14 di laptop, 3.13 di Colab.
- Daftar pustaka dibuat dengan `pip freeze` (`requirements.txt`), bukan lock file `uv` yang diminta TOR.
- Pengukuran 8 thread pada laptop 4 core fisik termasuk oversubscription.
- Profil memori hanya mengukur RAM proses CPU, bukan memori GPU, dengan pengambilan sampel tiap 5 ms.

## Struktur repositori

```
data/        download_verified_datasets.py; data/verified/ dibuat oleh skrip dan diabaikan Git
src/         rf_kernels.py (FFT dan korelasi CPU), gpu_kernels.py (kernel korelasi CUDA)
bench/       cpu_bench.py, gpu_bench.py, fft_batch.py (uji penyebab FFT)
tests/       test_kebenaran.py, test_gpu.py, test_radioml.py
results/     CSV mentah, ringkasan, grafik PNG, catatan lingkungan, dan hasil uji FFT
```

## Sitasi

- T. J. O'Shea and N. West, "Radio Machine Learning Dataset Generation with GNU Radio," Proc. GNU Radio Conference, 2016 (dataset RadioML 2016.10A).
- Sinyal I/Q sintetis dibuat dengan skrip kelompok (seed 2026). Di laporan ditulis sebagai "sinyal I/Q sintetis (QPSK, AWGN)", bukan RadioML.

## Penggunaan AI

Alat AI yang digunakan adalah Claude (Anthropic) melalui antarmuka chat. Penggunaannya meliputi: menulis draf kode benchmark, kernel korelasi CUDA, skrip analisis, dan tes; menyusun draf README, teks paper, dan kerangka slide; menyunting bahasa; serta membantu menyusun pembahasan dari hasil pengukuran.

Semua angka dalam paper dan README berasal dari file log di folder results yang dihasilkan oleh eksekusi kode, dan tidak ada angka yang dibuat atau diubah oleh AI. Daftar referensi awalnya disusun dengan bantuan AI, sehingga setiap referensi perlu diperiksa terhadap sumber aslinya. Kelompok bertanggung jawab atas isi dan memahami kode serta hasil yang dilaporkan.
