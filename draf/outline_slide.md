# Kerangka slide demo Topik A (Hari 19–20)

> Catatan: ini kerangka. Isi setiap slide dengan kata-kata kalian sendiri, dan pastikan setiap anggota bisa menjawab pertanyaan tentang bagian yang ia presentasikan.

1. **Judul**: Perbandingan CPU Multi-core dan GPU untuk FFT dan Korelasi Sinyal I/Q RF. Kelompok 11 dan nama anggota.
2. **Masalah dan pertanyaan riset**: pada ukuran berapa GPU mulai lebih cepat, dan komponen apa yang mendominasi.
3. **Data**: sinyal sintetis (seed 2026) dan RadioML 2016.10A asli. Sebut hash dan cara verifikasi.
4. **Pendekatan**: baseline sekuensial, CPU paralel (scipy.fft dan Numba), GPU (CuPy dan kernel korelasi).
5. **Cara mengukur**: warm-up, 5 run, median, dan pemisahan transfer serta kernel dengan CUDA event.
6. **Kebenaran**: error relatif di bawah 1e-4, dengan error maksimum GPU sekitar 3 × 10⁻⁷.
7. **Scaling CPU korelasi**: grafik speedup untuk 1, 2, 4, 8 thread, dan penjelasan 4 core fisik.
8. **FFT CPU**: temuan negatif, tidak ada speedup. Tunjukkan uji batch dan bahwa penyebabnya belum diketahui.
9. **GPU vs CPU**: grafik log-log, titik impas, dan persentase transfer pada FFT.
10. **Keterbatasan**: variasi antar-run, Colab 1 core fisik, data sintetis, RadioML belum diuji kinerjanya.
11. **Kesimpulan**
12. **Penggunaan AI dan referensi**
