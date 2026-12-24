import numpy as np
import scipy.fft as sfft
from numba import njit, prange


def fft_seq(x):
    """FFT sekuensial terbaik: scipy.fft dengan satu worker (tanpa paralel)."""
    return sfft.fft(x, workers=1)


def fft_cpu(x, p):
    """FFT paralel CPU: scipy.fft dengan p worker (thread)."""
    return sfft.fft(x, workers=p)


@njit
def korelasi_seq(x, h):
    """Korelasi silang x dengan template h (mode 'valid'), satu thread."""
    n = x.shape[0] - h.shape[0] + 1
    y = np.empty(n, dtype=np.complex64)
    for i in range(n):
        acc = np.complex64(0)
        for k in range(h.shape[0]):
            acc += x[i + k] * np.conj(h[k])
        y[i] = acc
    return y


@njit(parallel=True)
def korelasi_par(x, h):
    """Sama seperti korelasi_seq, tetapi iterasi luar dibagi ke banyak thread."""
    n = x.shape[0] - h.shape[0] + 1
    y = np.empty(n, dtype=np.complex64)
    for i in prange(n):
        acc = np.complex64(0)
        for k in range(h.shape[0]):
            acc += x[i + k] * np.conj(h[k])
        y[i] = acc
    return y
