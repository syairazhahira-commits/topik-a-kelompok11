"""Kernel korelasi untuk GPU (CuPy). Hasilnya harus sama dengan korelasi_seq di rf_kernels.py."""
import cupy as cp
import numpy as np

# Setiap thread menghitung satu y[i]. Struct cf punya tata letak memori yang sama dengan complex64.
_KODE_CUDA = r"""
struct cf { float re; float im; };

extern "C" __global__
void korelasi(const cf* x, const cf* h, cf* y, const int n, const int m) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n - m + 1) return;
    float re = 0.0f, im = 0.0f;
    for (int k = 0; k < m; ++k) {
        cf a = x[i + k];
        cf b = h[k];
        re += a.re * b.re + a.im * b.im;   // a * conj(b): bagian real
        im += a.im * b.re - a.re * b.im;   // a * conj(b): bagian imajiner
    }
    cf out;
    out.re = re;
    out.im = im;
    y[i] = out;
}
"""
_kernel = cp.RawKernel(_KODE_CUDA, "korelasi")


def korelasi_gpu(x, h):
    """x, h: array cupy complex64. Mengembalikan y[i] = sum_k x[i+k] * conj(h[k]), mode 'valid'."""
    n, m = int(x.shape[0]), int(h.shape[0])
    nout = n - m + 1
    y = cp.empty(nout, dtype=cp.complex64)
    threads = 256
    blocks = (nout + threads - 1) // threads
    _kernel((blocks,), (threads,), (x, h, y, np.int32(n), np.int32(m)))
    return y
