import numpy as np
import soundfile as sf
import torch
from ml_collections import ConfigDict

from rvc.cover import mix_tracks
from rvc.separation.utils import demix


def test_demix_identity_reconstructs_input_with_batches():
    config = ConfigDict({
        "audio": {"chunk_size": 1000},
        "inference": {"num_overlap": 2, "batch_size": 4},
        "training": {"target_instrument": "vocals", "instruments": ["vocals", "other"]},
    })
    mix = np.random.default_rng(0).standard_normal((2, 5300)).astype(np.float32)
    out = demix(config, lambda x: x[:, None], mix, "cpu")["vocals"]
    np.testing.assert_allclose(out, mix, atol=1e-5)


def test_mix_tracks_resamples_and_does_not_clip(tmp_path):
    sf.write(tmp_path / "i.wav", np.full((4410, 2), 0.9), 44100, subtype="FLOAT")
    sf.write(tmp_path / "v.wav", np.full(4000, 0.9), 40000, subtype="FLOAT")
    out = mix_tracks(tmp_path / "v.wav", tmp_path / "i.wav", tmp_path / "o.wav")
    data, sr = sf.read(out)
    assert sr == 44100 and data.shape[1] == 2
    assert np.abs(data).max() <= 1.0
