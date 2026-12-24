import numpy as np
from src.rf_kernels import fft_cpu, korelasi_seq, korelasi_par


def err_rel(a, b):
    a = np.asarray(a, dtype=np.complex128)
    b = np.asarray(b, dtype=np.complex128)
    return np.linalg.norm(a - b) / np.linalg.norm(a)


def test_fft_paralel_lolos_ambang():
    rng = np.random.default_rng(0)
    x = (rng.normal(size=10**5) + 1j * rng.normal(size=10**5)).astype(np.complex64)
    ref = np.fft.fft(x.astype(np.complex128))
    assert err_rel(ref, fft_cpu(x, 4)) < 1e-4


def test_korelasi_paralel_sama_dengan_seq():
    rng = np.random.default_rng(0)
    x = (rng.normal(size=5000) + 1j * rng.normal(size=5000)).astype(np.complex64)
    h = (rng.normal(size=128) + 1j * rng.normal(size=128)).astype(np.complex64)
    assert err_rel(korelasi_seq(x, h), korelasi_par(x, h)) < 1e-4
    assert err_rel(np.correlate(x, h, mode="valid"), korelasi_seq(x, h)) < 1e-4
