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

```bash
pip install -r requirements.txt
python data/download_verified_datasets.py verify --topik A
python -m pytest tests/ -q
python bench/cpu_bench.py --p 1,2,4,8     # di laptop, charger tercolok, mode Best Performance
python bench/gpu_bench.py                 # di Google Colab (GPU T4), folder proyek yang sama
python results/analisis_dan_grafik.py     # membaca kedua file CSV di results/
```

Tes di laptop menghasilkan `2 passed, 1 skipped` (tes GPU dilewati karena tidak ada GPU). Di Colab, hasilnya `4 passed`.

## Hasil utama

Hasil ini berasal dari `results/cpu_topik_a.csv` (run dengan charger dan Best Performance) dan `results/gpu_topik_a.csv`. Angka berupa median 5 run, dalam detik, untuk N = 10⁷ sampel.

| Pendekatan | Waktu (s) | Speedup terhadap 1 thread |
|---|---|---|
| Korelasi CPU, 1 thread | 3,737 | 1,00 |
| Korelasi CPU, 2 thread | 2,270 | 1,65 |
| Korelasi CPU, 4 thread | 1,528 | 2,45 |
| Korelasi CPU, 8 thread | 1,278 | 2,93 |
| FFT CPU, 1 thread | 0,223 | 1,00 |
| FFT CPU, 2 / 4 / 8 thread | 0,224 / 0,224 / 0,222 | sekitar 1,00 |
| Korelasi GPU (kirim + hitung + ambil) | 0,076 | — |
| FFT GPU (kirim + hitung + ambil) | 0,056 | — |

- Titik impas (N terkecil saat GPU lebih cepat dari CPU terbaik): korelasi pada 10⁴, dengan dan tanpa transfer. FFT pada 10⁵.
- Error relatif GPU terhadap referensi CPU maksimum 2,9 × 10⁻⁷, jauh di bawah ambang 10⁻⁴.
- Waktu pemanasan (kompilasi Numba dan pembuatan plan cuFFT) dicatat sebagai baris `warmup` dan tidak masuk median.
Statistik: median, rata-rata, dan standar deviasi dihitung dari results/cpu_topik_a.csv (fase inti). Baris warmup di results/gpu_topik_a.csv mencatat waktu panggilan pertama (cold-start) yang tidak masuk median.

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
- Profil memori (RAM dan memori GPU saat benchmark berjalan) belum diukur.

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

Asisten AI (Claude) membantu menulis draf kode benchmark, kernel GPU, skrip analisis, kerangka README, draf paper IEEE, dan slide demo. Dosen mengizinkan penggunaan AI secara penuh dengan syarat setiap anggota memahami isinya. Semua angka di README dan file CSV berasal dari eksekusi kode di laptop dan Colab. Tidak ada angka yang dibuat atau diubah oleh AI. Kelompok bertanggung jawab memahami dan menjelaskan setiap bagian kode dan hasilnya.
