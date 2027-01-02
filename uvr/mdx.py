"""Inference for UVR's MDX-Net ONNX models."""

import numpy as np
import torch

HOP = 1024


class MDXNet:
    """Runs one MDX-Net model on ``(2, samples)`` audio at 44.1 kHz."""

    def __init__(self, model_path, dim_f, dim_t, n_fft, compensate, device="cpu", session=None):
        if session is None:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            if str(device).startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")
            options = ort.SessionOptions()
            options.enable_cpu_mem_arena = False  # far lower peak RAM on CPU
            session = ort.InferenceSession(model_path, options, providers=providers)
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.device = device
        self.dim_f, self.dim_t, self.n_fft, self.compensate = dim_f, dim_t, n_fft, compensate
        self.chunk = HOP * (dim_t - 1)
        self.window = torch.hann_window(n_fft, periodic=True).to(device)

    def _run_chunk(self, wave, denoise):
        x = torch.from_numpy(wave).to(self.device)
        spec = torch.stft(x, self.n_fft, HOP, window=self.window, center=True, return_complex=True)
        spec = torch.view_as_real(spec).permute(0, 3, 1, 2).reshape(1, 4, -1, self.dim_t)
        spec = spec[:, :, :self.dim_f].clone()
        spec[:, :, :3] = 0  # rumble below ~20 Hz
        inp = spec.cpu().numpy()

        out = self.session.run(None, {self.input_name: inp})[0]
        if denoise:
            out = (out - self.session.run(None, {self.input_name: -inp})[0]) / 2

        out = torch.from_numpy(out).to(self.device)
        full = out.new_zeros(1, 4, self.n_fft // 2 + 1, self.dim_t)
        full[:, :, :self.dim_f] = out
        full = full.reshape(2, 2, -1, self.dim_t).permute(0, 2, 3, 1).contiguous()
        wave = torch.istft(torch.view_as_complex(full), self.n_fft, HOP,
                           window=self.window, center=True)
        return wave.cpu().numpy()

    def process(self, mix, denoise=True):
        """Return the model's primary stem, same shape as ``mix``."""
        mix = np.asarray(mix, dtype=np.float32)
        peak = float(np.abs(mix).max()) or 1.0
        trim = self.n_fft // 2
        step = self.chunk - 2 * trim
        length = mix.shape[1]
        pad = step - length % step
        padded = np.pad(mix / peak, ((0, 0), (trim, pad + trim))).astype(np.float32)
        pieces = [
            self._run_chunk(padded[:, i:i + self.chunk], denoise)[:, trim:-trim]
            for i in range(0, length + pad, step)
        ]
        return np.concatenate(pieces, axis=1)[:, :length] * peak * self.compensate
