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


class _StubEmbedder:
    def extract_features(self, source, padding_mask, output_layer):
        frames = source.shape[-1] // 320
        return (torch.zeros(source.shape[0], frames, 768),)


def test_rvc_class_converts_with_tiny_random_model(tmp_path, monkeypatch):
    from rvc import RVC, Config
    from rvc.infer import infer
    from rvc.lib.algorithm.synthesizers import Synthesizer

    monkeypatch.setattr(infer, "check_predictors", lambda *_: None)
    monkeypatch.setattr(infer, "check_embedders", lambda *_: None)
    model_config = [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11],
                    [[1, 3, 5]] * 3, [10, 10, 2, 2], 512, [16, 16, 4, 4], 1, 256, 40000]
    net = Synthesizer(*model_config, use_f0=1, text_enc_hidden_dim=768)
    torch.save({"config": model_config, "weight": net.state_dict(), "f0": 1, "version": "v2"},
               tmp_path / "voice.pth")
    config = Config(cpu_mode=True, f0_method="pm")
    config.hubert_model = _StubEmbedder()
    sf.write(tmp_path / "in.wav", 0.1 * np.random.default_rng(0).standard_normal(16000), 16000)

    with RVC(str(tmp_path / "voice.pth"), config) as rvc:
        for name, options, rate in (("a.wav", {"resample_sr": 22050}, 22050), ("b.wav", {}, 40000)):
            out = rvc.convert(str(tmp_path / "in.wav"), str(tmp_path / name), **options)
            assert sf.info(out).samplerate == rate  # resampling must not stick to the model
        written = rvc.convert(str(tmp_path))
        assert written and all(p.endswith("_output.wav") for p in written)


def test_make_cover_passes_options_through(tmp_path, monkeypatch):
    import shutil

    import rvc.separation
    from rvc import RVC, make_cover
    from rvc.infer import infer

    class FakeSeparator:
        def __init__(self, **_):
            pass

        def separate(self, song, out_dir):
            paths = {k: f"{out_dir}/{k}.wav" for k in ("vocals", "instrumental")}
            for path in paths.values():
                shutil.copy(song, path)
            return paths

    class FakeEngine:
        def __init__(self, *_):
            pass

        def convert_audio(self, source, target, **options):
            assert options["pitch"] == 5
            shutil.copy(source, target)

        def cleanup(self):
            pass

    monkeypatch.setattr(rvc.separation, "Separator", FakeSeparator)
    monkeypatch.setattr(infer, "VoiceConverter", FakeEngine)
    monkeypatch.setattr(RVC, "_options", lambda self, options: options)
    config = type("C", (), {"device": "cpu"})()
    (tmp_path / "voice.pth").touch()
    sf.write(tmp_path / "song.wav", np.zeros((1000, 2)), 44100)
    out = make_cover(str(tmp_path / "song.wav"), str(tmp_path / "voice.pth"),
                     str(tmp_path / "cover.wav"), config=config, pitch=5,
                     keep_stems=str(tmp_path))
    assert sf.info(out).frames == 1000
