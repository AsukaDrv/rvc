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


def cover_song(rvc, separator, song_path, output_path, keep_stems,
               vocal_gain_db, instrumental_gain_db, options):
    """Separate, convert and mix. Use :meth:`rvc.RVC.cover` or :func:`make_cover`."""
    with tempfile.TemporaryDirectory() as tmp:
        work = keep_stems or tmp
        stems = separator.separate(song_path, work)
        converted = os.path.join(work, "vocals_converted.wav")
        rvc.convert(stems["vocals"], converted, **{**options, "export_format": "wav"})
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        return mix_tracks(converted, stems["instrumental"], output_path,
                          vocal_gain_db, instrumental_gain_db)


def make_cover(song_path, model_path, output_path="cover.wav", *, config=None, **options):
    """One-shot version of :meth:`rvc.RVC.cover`."""
    from rvc.infer.infer import RVC

    if not os.path.isfile(song_path):
        raise FileNotFoundError(f"Song not found: {song_path}")
    with RVC(model_path, config) as rvc:
        return rvc.cover(song_path, output_path, **options)
