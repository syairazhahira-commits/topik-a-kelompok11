# Draf Paper Topik A (untuk ditulis ulang ke template IEEE)

> Catatan untuk kelompok: draf ini dibuat dengan bantuan AI dari hasil pengukuran yang sudah ada. Sebelum dipakai, setiap anggota wajib membaca, memahami, dan menulis ulang dengan kalimat sendiri. Penggunaan AI harus diungkapkan di paper. Draf ini memakai bahasa Indonesia; ubah ke bahasa Inggris jika dosen mensyaratkan.

## Judul

Perbandingan CPU Multi-core dan GPU untuk FFT dan Korelasi Sinyal I/Q RF

## Abstrak

Penelitian ini membandingkan waktu pemrosesan transformasi Fourier cepat (FFT) dan korelasi silang pada sinyal I/Q kompleks dengan ukuran sepuluh ribu hingga sepuluh juta sampel. Pembandingnya adalah CPU laptop dengan 1, 2, 4, dan 8 thread, serta GPU Tesla T4 di Google Colab. Waktu transfer data dan waktu komputasi kernel diukur secara terpisah. Hasil menunjukkan bahwa korelasi pada CPU memperoleh percepatan 2,93 kali dengan 8 thread, tetapi efisiensinya turun karena laptop hanya memiliki 4 core fisik. Untuk korelasi, GPU sekitar 17 kali lebih cepat daripada CPU 8 thread termasuk transfer data, dengan titik impas pada sepuluh ribu sampel. Untuk FFT, paralelisasi dengan pustaka SciPy tidak memberikan percepatan pada laptop ini, dan transfer data memakan sekitar 95 persen waktu GPU. Seluruh hasil GPU memenuhi kriteria kebenaran dengan error relatif maksimum sekitar 0,0000003.

**Kata kunci**: komputasi paralel, GPU, FFT, korelasi, sinyal RF, speedup

## I. Pendahuluan

Pemrosesan sinyal radio frekuensi (RF) membutuhkan operasi FFT dan korelasi pada aliran data yang panjang. Untuk sistem yang memproses data secara terus-menerus, waktu komputasi menentukan apakah sistem bisa berjalan secara real-time.

Penelitian ini menjawab dua pertanyaan. Pertama, pada ukuran sinyal berapa GPU mulai lebih cepat daripada CPU multi-core. Kedua, komponen apa yang paling berpengaruh pada ukuran kecil, yaitu transfer data antara CPU dan GPU, peluncuran kernel, atau pembuatan plan cuFFT.

Kontribusi penelitian ini adalah pengukuran yang memisahkan waktu transfer dan waktu kernel, disertai uji kebenaran pada setiap ukuran, serta catatan temuan yang tidak sesuai dengan dugaan awal, yaitu FFT CPU yang tidak mendapat percepatan.

## II. Metodologi dan Arsitektur

### A. Data

Penelitian memakai tiga sumber data, semuanya dibuat dengan skrip yang sama dan diverifikasi dengan SHA-256.

1. **Sinyal sintetis untuk FFT**: aliran 10.000.000 sampel QPSK pada SNR 10 dB, bertipe complex64. Untuk setiap ukuran N, diambil potongan awal aliran tersebut.
2. **Frame sintetis**: 15.000 frame (5 modulasi, 6 SNR, masing-masing 500 frame), berbentuk (2, 128).
3. **RadioML 2016.10A** (DeepSig): 220.000 frame, 11 modulasi, SNR −20 sampai 18 dB. Digunakan untuk uji kebenaran korelasi.

Template korelasi berupa 128 sampel kompleks acak dengan seed 2026. Data sintetis dilaporkan sebagai "sinyal I/Q sintetis (QPSK, AWGN)", bukan sebagai RadioML.

### B. Pendekatan yang Dibandingkan

- **Baseline sekuensial**: scipy.fft dengan satu worker untuk FFT, dan loop korelasi satu thread yang dikompilasi dengan Numba.
- **CPU paralel**: scipy.fft dengan parameter workers untuk FFT, dan Numba dengan prange untuk korelasi.
- **GPU**: CuPy untuk FFT, dan kernel CUDA untuk korelasi yang ditulis sendiri, dijalankan di Tesla T4.

### C. Lingkungan

CPU: Intel Core i7-8550U (4 core fisik, 8 thread), RAM 8 GB, Windows dengan WSL2 Ubuntu 26.04, Python 3.14.4, numpy 2.5.5, scipy 1.18.1, numba 0.68.1. Pengukuran dilakukan dengan charger tercolok dan mode performa.

GPU: Tesla T4 pada Google Colab, driver 580.82.07, CUDA 13.0, CuPy 14.0.1, Python 3.13.18. CPU Colab hanya memiliki 1 core fisik dengan 2 thread.

### D. Prosedur Pengukuran

Setiap konfigurasi dijalankan satu kali sebagai warm-up, dan waktunya tidak dihitung. Setelah itu dilakukan 5 run. Laporan memakai median dan simpangan baku. Pada GPU, waktu transfer dari CPU ke GPU, waktu kernel, dan waktu transfer kembali dicatat dengan CUDA event dan sinkronisasi. Panggilan pertama yang mencakup kompilasi dan pembuatan plan dicatat terpisah sebagai waktu pemanasan.

### E. Kriteria Kebenaran

Hasil setiap implementasi dibandingkan dengan referensi complex128 menggunakan error relatif ‖a − b‖ / ‖a‖. Ambangnya 1 × 10⁻⁴. Fungsi np.allclose dengan toleransi bawaan tidak digunakan karena tidak sesuai untuk complex64.

## III. Hasil dan Pembahasan

### A. Kebenaran

Error relatif maksimum untuk GPU adalah sekitar 2,9 × 10⁻⁷ untuk FFT dan 2,0 × 10⁻⁷ untuk korelasi. Keduanya jauh di bawah ambang. Uji kebenaran korelasi pada CPU juga memakai lima frame RadioML asli. Semua lolos.

### B. Strong Scaling CPU

Tabel I berisi waktu median untuk N = 10.000.000 sampel.

**Tabel I. Waktu median dan speedup pada N = 10⁷ (detik)**

| Pendekatan | Waktu | Speedup | Efisiensi |
|---|---|---|---|
| Korelasi, 1 thread | 3,737 | 1,00 | 1,00 |
| Korelasi, 2 thread | 2,270 | 1,65 | 0,82 |
| Korelasi, 4 thread | 1,528 | 2,45 | 0,61 |
| Korelasi, 8 thread | 1,278 | 2,93 | 0,37 |
| FFT, 1 thread | 0,223 | 1,00 | 1,00 |
| FFT, 8 thread | 0,222 | 1,00 | 0,13 |

*Keterangan tabel: angka tabel diambil dari run dengan charger tercolok dan mode performa.*

Ketiga pertanyaan untuk grafik ini dijawab sebagai berikut:

- **Apa polanya?** Korelasi mendapat percepatan yang jelas, tetapi tidak linear. Dari 4 ke 8 thread, speedup naik sedikit dan efisiensi turun.
- **Apa penyebab dan buktinya?** Laptop memiliki 4 core fisik. Karp–Flatt sekitar 0,21 untuk 2 dan 4 thread, lalu naik menjadi 0,25 untuk 8 thread. Ini konsisten dengan hyperthreading, tetapi belum diuji langsung.
- **Apa rekomendasinya?** Untuk laptop ini, jumlah thread sebaiknya sama dengan jumlah core fisik.

### C. GPU: Transfer dan Kernel

Pada N = 10.000.000 sampel, waktu total GPU untuk FFT adalah 0,056 detik. Dari jumlah itu, waktu kernel hanya 0,003 detik. Sisanya adalah transfer data. Untuk korelasi, waktu total GPU adalah 0,076 detik, dengan kernel 0,022 detik.

Dibandingkan CPU 8 thread, korelasi GPU sekitar 17 kali lebih cepat secara total, dan sekitar 57 kali lebih cepat jika hanya menghitung kernel. FFT GPU sekitar 4 kali lebih cepat daripada CPU 1 thread, tetapi hanya 3 persen waktunya yang berupa komputasi.

### D. Titik Impas

Titik impas adalah ukuran terkecil saat GPU lebih cepat daripada CPU terbaik. Untuk korelasi, titik impas berada pada 10.000 sampel, baik dengan maupun tanpa transfer. Untuk FFT, titik impas berada pada 100.000 sampel.

### E. Temuan Negatif: FFT CPU

FFT pada CPU tidak mendapat percepatan dari parameter workers, baik untuk satu sinyal panjang maupun untuk 1.000 sinyal pendek. Uji batch menunjukkan thread aktif, dengan rasio waktu CPU terhadap waktu tunggu sekitar 5,5 pada 8 worker, tetapi waktu tidak berkurang. Penyebabnya belum diidentifikasi. Dugaan yang belum diuji adalah overhead pembagian kerja atau keterbatasan bandwidth memori.

### F. Variasi Antar-Run

Korelasi CPU 1 thread pada N = 10.000.000 tercatat 4,71 detik (run 1), 5,09 detik (run 2, tanpa charger), dan 3,74 detik (run 3, dengan charger). Hasil yang dilaporkan berasal dari run 3.

## IV. Kesimpulan dan Keterbatasan

Pada korelasi, GPU lebih cepat daripada CPU mulai 10.000 sampel, dan tetap lebih cepat meskipun transfer data dihitung. Pada FFT, transfer data mendominasi waktu GPU, dan paralelisasi CPU dengan SciPy tidak memberikan percepatan pada laptop ini.

Keterbatasan penelitian ini: pengukuran CPU hanya di satu laptop dengan 4 core fisik; GPU hanya di satu jenis kartu; Colab hanya memiliki 1 core fisik sehingga tidak dipakai untuk scaling CPU; variasi antar-run masih cukup besar; uji kinerja deteksi pada RadioML belum dilakukan; dan penyebab FFT yang tidak mendapat percepatan belum diketahui.

## Penggunaan AI

Asisten AI (Claude) membantu menulis draf kode benchmark, kernel GPU, skrip analisis, dan draf teks paper. Semua angka berasal dari eksekusi kode oleh kelompok, dan tidak ada angka yang dibuat atau diubah oleh AI. Setiap anggota kelompok bertanggung jawab memahami dan menjelaskan kode dan hasil.

## Referensi

[1] T. J. O'Shea and N. West, "Radio Machine Learning Dataset Generation with GNU Radio," in Proc. GNU Radio Conference, 2016.
[2] C. R. Harris et al., "Array programming with NumPy," Nature, vol. 585, pp. 357–362, 2020.
[3] P. Virtanen et al., "SciPy 1.0: fundamental algorithms for scientific computing in Python," Nature Methods, vol. 17, pp. 261–272, 2020.
[4] S. K. Lam, A. Pitrou, and S. Seibert, "Numba: A LLVM-based Python JIT compiler," in Proc. LLVM-HPC Workshop, 2015.
[5] R. Okuta et al., "CuPy: A NumPy-compatible library for NVIDIA GPU calculations," in Proc. Workshop on Machine Learning Systems (LearningSys), 2017.

> Periksa ulang format setiap referensi sesuai gaya IEEE sebelum dikumpulkan.
