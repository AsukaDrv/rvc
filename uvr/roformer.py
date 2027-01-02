"""PyTorch (Roformer-style) models."""

import torch

from uvr.utils import demix, get_model_from_config


class TorchModel:
    """Runs a config + checkpoint model and returns its vocals stem."""

    def __init__(self, model_type, config_path, checkpoint, device):
        self.device = device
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
        audio = self.config.audio
        self.sample_rate = getattr(audio, "sample_rate", None) or getattr(audio, "samplerate", 44100)

    def process(self, mix):
        mean, std = 0.0, 1.0
        if self.config.inference.get("normalize", False):
            mono = mix.mean(0)
            mean, std = mono.mean(), mono.std() + 1e-8
        stems = demix(self.config, self.model, (mix - mean) / std, self.device,
                      pbar=True, model_type=self.model_type)
        stems = {k.lower(): v * std + mean for k, v in stems.items()}
        if "vocals" not in stems:
            raise ValueError(f"Model has no 'vocals' stem: {list(stems)}")
        return stems["vocals"]
