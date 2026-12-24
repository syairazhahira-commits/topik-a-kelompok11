import numpy as np
import pytest

cp = pytest.importorskip("cupy")   # di laptop tanpa GPU, tes ini dilewati
from src.gpu_kernels import korelasi_gpu
from src.rf_kernels import korelasi_seq


def err_rel(a, b):
    a = np.asarray(a, dtype=np.complex128)
    b = np.asarray(b, dtype=np.complex128)
    return np.linalg.norm(a - b) / np.linalg.norm(a)


def test_korelasi_gpu_sama_dengan_cpu():
    rng = np.random.default_rng(0)
    x = (rng.normal(size=5000) + 1j * rng.normal(size=5000)).astype(np.complex64)
    h = (rng.normal(size=128) + 1j * rng.normal(size=128)).astype(np.complex64)
    yg = cp.asnumpy(korelasi_gpu(cp.asarray(x), cp.asarray(h)))
    assert err_rel(korelasi_seq(x, h), yg) < 1e-4


def test_fft_gpu_lolos_ambang():
    rng = np.random.default_rng(0)
    x = (rng.normal(size=10**5) + 1j * rng.normal(size=10**5)).astype(np.complex64)
    ref = np.fft.fft(x.astype(np.complex128))
    yg = cp.asnumpy(cp.fft.fft(cp.asarray(x)))
    assert err_rel(ref, yg) < 1e-4
