# Design Brief Topik A (draf 1 halaman)

> Catatan untuk kelompok: ini draf. Kalau Design Brief sudah dikumpulkan di Checkpoint 1, abaikan file ini. Isi dengan rencana awal kelompok, bukan hasil. Tulis ulang dengan kalimat sendiri.

**Kelompok 11**: Alisha Zhahira Zulfis (2411511015), Dwi Sonnia Rahmadani (2411511017), Khalisah Iori Syakirah (2411511019)

## 1. Hipotesis
GPU memberi percepatan untuk korelasi pada ukuran sinyal dari sepuluh ribu sampel, bahkan dengan waktu transfer data. Untuk FFT, transfer data kemungkinan menjadi faktor pembatas.

## 2. Pendekatan
- Sekuensial: numpy.fft dan loop korelasi satu thread sebagai baseline.
- CPU paralel: scipy.fft dengan parameter workers untuk FFT; Numba dengan prange untuk korelasi.
- GPU: CuPy untuk FFT, dan kernel CUDA buatan sendiri untuk korelasi, di Google Colab dengan Tesla T4.

## 3. Alternatif yang ditolak
- **FFT di Numba (@njit):** Numba tidak mendukung np.fft di dalam kode @njit.
- **Menulis FFT sendiri:** dilarang oleh TOR, dan tidak perlu karena scipy.fft sudah tersedia.
- **Colab untuk scaling CPU:** Colab hanya memiliki 1 core fisik dan 2 thread, sehingga tidak cukup untuk p = 4 dan 8.
- **Satu ukuran data saja:** TOR mewajibkan 10^4, 10^5, 10^6, dan 10^7 sampel.

## 4. Rencana eksperimen
- Ukuran: 10.000, 100.000, 1.000.000, dan 10.000.000 sampel.
- CPU: p = 1, 2, 4, 8 di laptop, dengan charger tercolok dan mode performa.
- GPU: waktu kirim, hitung, dan ambil dicatat terpisah dengan CUDA event.
- Setiap konfigurasi: satu warm-up, lalu minimal 5 run. Laporan memakai median dan simpangan baku.
- Kriteria kebenaran: error relatif di bawah 1e-4, dilaporkan per ukuran.

## 5. Risiko
- Variasi waktu laptop akibat daya dan suhu.
- Colab hanya memiliki 1 core fisik, sehingga scaling CPU tidak diukur di sana.
- Perbandingan lintas mesin (CPU laptop, GPU Colab) harus melaporkan spesifikasi kedua mesin.
