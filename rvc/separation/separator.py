"""Small, load-once Python API around the separation models."""

import logging
import os

import librosa
import numpy as np
import requests
import soundfile as sf
import torch
from tqdm import tqdm

from rvc.separation.utils import demix, get_model_from_config

logger = logging.getLogger(__name__)

_UVR = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models"
_CFG = "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/mdx_c_configs"

PRESETS = {
    "bs_roformer": {
        "model_type": "bs_roformer",
        "checkpoint": f"{_UVR}/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "config": f"{_CFG}/model_bs_roformer_ep_317_sdr_12.9755.yaml",
    },
}
DEFAULT_PRESET = "bs_roformer"


def _download(url, folder):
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


class Separator:
    """Split a song into ``vocals`` and ``instrumental``.

    Use a preset (downloaded on first use), or pass your own
    ``model_type`` + ``config_path`` + ``checkpoint``.
    """

    def __init__(self, preset=DEFAULT_PRESET, model_type=None, config_path=None,
                 checkpoint=None, device=None, models_dir=None):
        custom = (model_type, config_path, checkpoint)
        if any(custom) and not all(custom):
            raise ValueError("model_type, config_path and checkpoint must be given together")
        if not any(custom):
            if preset not in PRESETS:
                raise ValueError(f"Unknown preset {preset!r}. Available: {', '.join(PRESETS)}")
            info = PRESETS[preset]
            folder = models_dir or os.path.join(os.getcwd(), "assets", "separation")
            model_type = info["model_type"]
            config_path = _download(info["config"], folder)
            checkpoint = _download(info["checkpoint"], folder)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(device)
        self.model_type = model_type
        self.model, self.config = get_model_from_config(model_type, config_path)

        # htdemucs checkpoints pickle extra objects; only load ones you trust.
        state = torch.load(checkpoint, map_location="cpu",
                           weights_only=model_type != "htdemucs")
        for key in ("state", "state_dict"):
            if key in state:
                state = state[key]
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def separate(self, input_path, output_dir="separated"):
        """Write ``<name>_vocals.wav`` and ``<name>_instrumental.wav``; return their paths."""
        if not os.path.isfile(input_path):
            raise FileNotFoundError(input_path)
        audio_cfg = self.config.audio
        sr = getattr(audio_cfg, "sample_rate", None) or getattr(audio_cfg, "samplerate", 44100)
        mix, _ = librosa.load(input_path, sr=sr, mono=False)
        if mix.ndim == 1:
            mix = np.stack([mix, mix])

        normalize = self.config.inference.get("normalize", False)
        mean, std = 0.0, 1.0
        if normalize:
            mono = mix.mean(0)
            mean, std = mono.mean(), mono.std() + 1e-8

        stems = demix(self.config, self.model, (mix - mean) / std, self.device,
                      pbar=True, model_type=self.model_type)
        stems = {k.lower(): v * std + mean for k, v in stems.items()}
        if "vocals" not in stems:
            raise ValueError(f"Model has no 'vocals' stem: {list(stems)}")
        vocals = stems["vocals"]

        os.makedirs(output_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(input_path))[0]
        paths = {}
        for stem, audio in (("vocals", vocals), ("instrumental", mix - vocals)):
            paths[stem] = os.path.join(output_dir, f"{name}_{stem}.wav")
            sf.write(paths[stem], audio.T, sr, subtype="FLOAT")
        return paths
