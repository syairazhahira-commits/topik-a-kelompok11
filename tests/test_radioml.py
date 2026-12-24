"""Uji kebenaran korelasi pada frame RadioML asli. Dilewati jika file belum diletakkan di data/verified/topik_a/."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from src.rf_kernels import korelasi_par, korelasi_seq

TOPIK = Path(__file__).resolve().parents[1] / "data/verified/topik_a"
RML = TOPIK / "RML2016.10a_dict.pkl"
MANIFEST = TOPIK / "dataset_manifest.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def err_rel(a, b):
    a = np.asarray(a, dtype=np.complex128)
    b = np.asarray(b, dtype=np.complex128)
    return np.linalg.norm(a - b) / np.linalg.norm(a)


@pytest.mark.skipif(not RML.exists(), reason="RadioML asli belum diletakkan di data/verified/topik_a/")
def test_korelasi_radioml_sesuai_manifest_dan_referensi():
    entri = json.loads(MANIFEST.read_text(encoding="utf-8")).get("external_files", {})
    if "RML2016.10a_dict.pkl" not in entri:
        pytest.skip("manifest belum memuat RadioML; jalankan freeze dengan --radioml")
    # Aturan dosen: pickle hanya dibuka setelah hash cocok dengan manifest.
    assert sha256(RML) == entri["RML2016.10a_dict.pkl"]["sha256"], "hash RadioML tidak cocok; jangan dibuka"
    with open(RML, "rb") as f:
        rml = pickle.load(f, encoding="latin1")
    rng = np.random.default_rng(2026)
    template = (rng.normal(size=128) + 1j * rng.normal(size=128)).astype(np.complex64)
    for kunci in list(rml.keys())[:5]:
        frame = rml[kunci][0]
        x = (frame[0] + 1j * frame[1]).astype(np.complex64)
        ref = np.correlate(x.astype(np.complex128), template.astype(np.complex128), mode="valid")
        assert err_rel(ref, korelasi_seq(x, template)) < 1e-4
        assert err_rel(ref, korelasi_par(x, template)) < 1e-4
