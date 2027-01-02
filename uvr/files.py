"""Download and audio file helpers."""

import os

import librosa
import numpy as np
import requests
import soundfile as sf
from tqdm import tqdm


def models_dir(folder=None):
    return folder or os.path.join(os.getcwd(), "assets", "separation")


def download(url, folder=None):
    folder = models_dir(folder)
    path = os.path.join(folder, url.rsplit("/", 1)[-1])
    if os.path.isfile(path):
        return path
    os.makedirs(folder, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(path + ".part", "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    os.replace(path + ".part", path)
    return path


def load_stereo(path, sr=44100):
    """Return ``(2, samples)`` float32 audio."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    audio, _ = librosa.load(path, sr=sr, mono=False)
    return np.stack([audio, audio]) if audio.ndim == 1 else audio[:2]


def save(path, audio, sr=44100):
    """Write ``(channels, samples)`` audio without ever leaving a partial file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path + ".part", audio.T, sr, format="WAV", subtype="FLOAT")
    os.replace(path + ".part", path)
    return path
