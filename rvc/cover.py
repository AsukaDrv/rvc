"""AI cover pipeline: separate -> convert vocals with RVC -> mix back."""

import os
import tempfile

import librosa
import numpy as np
import soundfile as sf


def mix_tracks(vocals_path, instrumental_path, output_path,
               vocal_gain_db=0.0, instrumental_gain_db=0.0):
    """Mix converted vocals over the instrumental, scaling down only if it would clip."""
    inst, sr = sf.read(instrumental_path, dtype="float32", always_2d=True)
    voc, voc_sr = sf.read(vocals_path, dtype="float32", always_2d=True)
    if voc_sr != sr:
        voc = librosa.resample(voc, orig_sr=voc_sr, target_sr=sr, axis=0)
    if voc.shape[1] != inst.shape[1]:
        voc = np.repeat(voc.mean(1, keepdims=True), inst.shape[1], axis=1)

    mixed = np.zeros((max(len(inst), len(voc)), inst.shape[1]), dtype=np.float32)
    mixed[:len(inst)] += inst * 10 ** (instrumental_gain_db / 20)
    mixed[:len(voc)] += voc * 10 ** (vocal_gain_db / 20)
    peak = np.abs(mixed).max()
    if peak > 0.99:
        mixed *= 0.99 / peak
    sf.write(output_path, mixed, sr)
    return output_path


def make_cover(song_path, model_path, output_path="cover.wav", *, separator=None,
               config=None, keep_stems=None, vocal_gain_db=0.0,
               instrumental_gain_db=0.0, **rvc_options):
    """Replace the singer in ``song_path`` with the RVC voice in ``model_path``.

    ``rvc_options`` are the same keywords as :meth:`rvc.RVClass.convert`
    (``pitch``, ``index_path``, ``index_rate``, ...). Set ``keep_stems`` to a
    folder to keep the intermediate files.
    """
    from rvc.infer.infer import RVClass
    from rvc.lib.config import Config
    from rvc.separation import Separator

    # Fail before the slow separation step, not after it.
    if not os.path.isfile(song_path):
        raise FileNotFoundError(f"Song not found: {song_path}")
    if not (os.path.isfile(model_path) and model_path.endswith(".pth")):
        raise FileNotFoundError(f"Voice model (.pth) not found: {model_path}")

    config = config or Config()
    separator = separator or Separator(device=config.device)

    with tempfile.TemporaryDirectory() as tmp:
        work = keep_stems or tmp
        stems = separator.separate(song_path, work)
        converted = os.path.join(work, "vocals_converted.wav")
        with RVClass(config, model_path) as rvc:
            rvc.convert(stems["vocals"], converted, **{**rvc_options, "export_format": "wav"})
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        return mix_tracks(converted, stems["instrumental"], output_path,
                          vocal_gain_db, instrumental_gain_db)
