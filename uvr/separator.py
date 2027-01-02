"""Load-once separator for any preset (MDX-Net or BS-Roformer) or a custom model."""

import os

import torch

from uvr.files import download, load_stereo, save
from uvr.models_list import DEFAULT_PRESET, PRESETS

# (primary stem, what is left after removing it)
_STEMS = {
    "vocals": ("vocals", "instrumental"),
    "instrumental": ("instrumental", "vocals"),
    "backing": ("backing", "lead"),
    "reverb": ("reverb", "dry"),
}


class Separator:
    """Split one audio file into two stems.

    ``preset`` is a key of :data:`uvr.PRESETS`; models are downloaded on first
    use. For your own Roformer-style model pass ``model_type``, ``config_path``
    and ``checkpoint`` together.
    """

    def __init__(self, preset=DEFAULT_PRESET, model_type=None, config_path=None,
                 checkpoint=None, device=None, models_dir=None):
        custom = (model_type, config_path, checkpoint)
        if any(custom) and not all(custom):
            raise ValueError("model_type, config_path and checkpoint must be given together")
        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._mdx = self._torch = None

        if not any(custom):
            if preset not in PRESETS:
                raise ValueError(f"Unknown preset {preset!r}. Available: {', '.join(PRESETS)}")
            info = PRESETS[preset]
            if info["type"] == "mdx":
                from uvr.mdx import MDXNet

                self._mdx = MDXNet(download(info["url"], models_dir),
                                   device=self.device, **info["params"])
                self.stems = _STEMS[info["primary"]]
                return
            model_type = info["type"]
            config_path = download(info["config"], models_dir)
            checkpoint = download(info["url"], models_dir)

        from uvr.roformer import TorchModel

        self._torch = TorchModel(model_type, config_path, checkpoint, self.device)
        self.stems = _STEMS["vocals"]

    def process(self, mix):
        """``(2, samples)`` array at 44.1 kHz -> ``{stem name: array}``."""
        first = (self._mdx or self._torch).process(mix)
        return {self.stems[0]: first, self.stems[1]: mix - first}

    def separate(self, input_path, output_dir="separated"):
        """Write one WAV per stem and return ``{stem name: path}``."""
        sr = self._torch.sample_rate if self._torch else 44100
        stems = self.process(load_stereo(input_path, sr))
        name = os.path.splitext(os.path.basename(input_path))[0]
        return {stem: save(os.path.join(output_dir, f"{name}_{stem}.wav"), audio, sr)
                for stem, audio in stems.items()}


def separate(input_path, output_dir="separated", preset=DEFAULT_PRESET, **kwargs):
    """One-shot helper around :class:`Separator`."""
    return Separator(preset, **kwargs).separate(input_path, output_dir)
