import os
import sys
import torch
import librosa
import logging
import warnings

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")

# Import RVC modules - these will work when the package is installed via pip
from rvc.lib.embedders import fairseq
from rvc.tools.cut import cut, restore
from rvc.infer.pipeline import Pipeline
from rvc.utils import clear_gpu_cache, check_predictors, check_embedders, load_audio
from rvc.lib.logging import get_logger, set_log_level
from rvc.lib.algorithm.synthesizers import Synthesizer
from rvc.lib.config import Config

# Configure logging to silence noisy libraries
for l in ["torch", "faiss", "omegaconf", "httpx", "httpcore", "faiss.loader", "numba.core", "urllib3", "transformers", "matplotlib"]:
    logging.getLogger(l).setLevel(logging.ERROR)


# Supported audio extensions for batch conversion.
_AUDIO_EXTS = ("wav", "mp3", "flac", "ogg", "opus", "m4a", "mp4",
               "aac", "alac", "wma", "aiff", "webm", "ac3")


# Per-conversion options and their defaults. `f0_method` and `embedder_model`
# are not listed: they come from Config unless passed explicitly.
DEFAULT_OPTIONS = dict(
    pitch=0,
    filter_radius=3,
    index_rate=0.5,
    volume_envelope=1,
    protect=0.5,
    hop_length=64,
    index_path=None,
    export_format="wav",
    resample_sr=0,
    f0_autotune=False,
    f0_autotune_strength=1,
    split_audio=False,
    clean_audio=False,
    clean_strength=0.7,
    formant_shifting=False,
    formant_qfrency=0.8,
    formant_timbre=0.8,
    proposal_pitch=False,
    proposal_pitch_threshold=255.0,
)


class RVC:
    """Voice conversion and AI covers. The voice model is loaded once.

        from rvc import RVC

        with RVC("voice.pth", index="voice.index") as rvc:
            rvc.convert("vocals.wav", "out.wav", pitch=12)   # one file
            rvc.convert("./folder", pitch=12)                # whole folder
            rvc.cover("song.mp3", "cover.wav")               # separate + convert + mix

    Any key of ``DEFAULT_OPTIONS``, plus ``f0_method`` and ``embedder_model``,
    can be passed to ``convert`` and ``cover``.
    """

    def __init__(self, model, config=None, *, index=None, sid=0, log_level=None):
        if not model or not str(model).endswith(".pth") or not os.path.isfile(model):
            raise FileNotFoundError(f"Voice model (.pth) not found: {model!r}")
        if log_level is not None:
            set_log_level(log_level)
        self.config = config or Config()
        self.index = index
        self._logger = get_logger("RVC")
        self._separator = None
        self._logger.info(f"Loading voice model: {model}")
        self._engine = VoiceConverter(self.config, str(model), sid)

    def convert(self, input_path, output_path="output.wav", **options):
        """Convert a file and return the output path.

        If ``input_path`` is a folder, every audio file in it is saved as
        ``<name>_output.<format>`` and the list of written paths is returned.
        """
        options = self._options(options)
        if os.path.isdir(input_path):
            return self._convert_folder(input_path, options)
        if not os.path.isfile(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")
        self._logger.info(f"Converting '{input_path}' -> '{output_path}'")
        self._engine.convert_audio(input_path, output_path, **options)
        return output_path

    run = convert

    def cover(self, song_path, output_path="cover.wav", *, keep_stems=None,
              vocal_gain_db=0.0, instrumental_gain_db=0.0, separator=None, **options):
        """Replace the singer of ``song_path`` with this voice."""
        from rvc.cover import cover_song
        from rvc.separation import Separator

        if not os.path.isfile(song_path):  # fail before loading the separator
            raise FileNotFoundError(f"Song not found: {song_path}")
        if separator is None:
            self._separator = self._separator or Separator(device=self.config.device)
            separator = self._separator
        return cover_song(self, separator, song_path, output_path, keep_stems,
                          vocal_gain_db, instrumental_gain_db, options)

    def close(self):
        """Release GPU memory."""
        self._separator = None
        self._engine.cleanup()

    cleanup = close

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _options(self, options):
        unknown = set(options) - set(DEFAULT_OPTIONS) - {"f0_method", "embedder_model"}
        if unknown:
            raise TypeError(f"Unknown option(s): {', '.join(sorted(unknown))}")
        merged = {**DEFAULT_OPTIONS, "index_path": self.index, **options}
        merged["f0_method"] = options.get("f0_method") or self.config.f0_method
        merged["embedder_model"] = options.get("embedder_model") or self.config.embedder_model
        check_predictors(merged["f0_method"])
        check_embedders(merged["embedder_model"])
        return merged

    def _convert_folder(self, folder, options):
        names = sorted(
            f for f in os.listdir(folder)
            if f.lower().endswith(_AUDIO_EXTS)
            and not os.path.splitext(f)[0].endswith("_output")  # skip old results
        )
        written = []
        for name in names:
            source = os.path.join(folder, name)
            target = os.path.splitext(source)[0] + f"_output.{options['export_format']}"
            try:
                self._engine.convert_audio(source, target, **options)
                written.append(target)
            except Exception as e:  # one bad file must not stop the batch
                self._logger.warning(f"Failed to convert '{name}': {e}")
        self._logger.info(f"Batch complete: {len(written)} of {len(names)} converted.")
        return written


class RVClass(RVC):
    """Old name and argument order, kept for existing scripts."""

    def __init__(self, config, pth_path, sid=0, log_level=None):
        super().__init__(pth_path, config, sid=sid, log_level=log_level)


def infer_main(config, pth_path=None, input_path=None, output_path="./output.wav", sid=0, **options):
    """One-shot conversion, kept for existing scripts. Prefer :class:`RVC`."""
    with RVC(pth_path, config, sid=sid) as rvc:
        return rvc.convert(input_path, output_path, **options)


run_inference_script = infer_main


class VoiceConverter:
    """Low-level engine: holds one loaded voice model. Most users want :class:`RVC`."""

    sample_rate = 16000

    def __init__(self, config, model_path, sid=0):
        self.config = config
        self.device = config.device
        self.sid = sid
        self.hubert_model = None
        self.loaded_model = model_path
        self._load(model_path)

    def _load(self, model_path):
        cpt = torch.load(model_path, map_location="cpu")
        weights = cpt["weight"]
        cpt["config"][-3] = self.n_spk = weights["emb_g.weight"].shape[0]
        self.tgt_sr = cpt["config"][-1]
        self.use_f0 = cpt.get("f0", 1)
        self.version = cpt.get("version", "v1")
        self.vocoder = cpt.get("vocoder", "Default")
        self.energy = cpt.get("energy", False)
        if self.vocoder != "Default":
            self.config.is_half = False

        net_g = Synthesizer(*cpt["config"], use_f0=self.use_f0,
                            text_enc_hidden_dim=768 if self.version == "v2" else 256,
                            vocoder=self.vocoder, energy=self.energy)
        del net_g.enc_q
        net_g.load_state_dict(weights, strict=False)
        net_g.eval().to(self.device)
        self.net_g = net_g.half() if self.config.is_half else net_g.float()
        self.vc = Pipeline(self.tgt_sr, self.config)

    def convert_audio(
        self,
        audio_input_path,
        audio_output_path,
        index_path,
        embedder_model,
        pitch,
        f0_method,
        index_rate,
        volume_envelope,
        protect,
        hop_length,
        filter_radius,
        export_format,
        resample_sr = 0,
        f0_autotune=False,
        f0_autotune_strength=1,
        split_audio=False,
        clean_audio=False,
        clean_strength=0.7,
        formant_shifting=False,
        formant_qfrency=0.8,
        formant_timbre=0.8,
        proposal_pitch=False,
        proposal_pitch_threshold=255.0
    ):
        audio = load_audio(audio_input_path, self.sample_rate, formant_shifting=formant_shifting, formant_qfrency=formant_qfrency, formant_timbre=formant_timbre)
        audio_max = np.abs(audio).max() / 0.95
        if audio_max > 1: audio /= audio_max

        if not self.hubert_model:
            if self.config.hubert_model is not None:
                self.hubert_model = self.config.hubert_model
            else:
                check_embedders(embedder_model)
                embedder_model_path = os.path.join(os.getcwd(), "assets", "models", embedder_model + ".pt")
                if not os.path.exists(embedder_model_path): raise FileNotFoundError(f"[ERROR] Not found embedder: {embedder_model}")

                models = fairseq.load_model(embedder_model_path).to(self.device).eval()
                self.hubert_model = models.half() if self.config.is_half else models.float()

        if split_audio:
            chunks = cut(
                audio,
                self.sample_rate,
                db_thresh=-60,
                min_interval=500
            )
            print(f"[INFO] Split Total: {len(chunks)}")
        else: chunks = [(audio, 0, 0)]

        converted_chunks = [
            (
                start,
                end,
                self.vc.pipeline(
                    model=self.hubert_model,
                    net_g=self.net_g,
                    sid=self.sid,
                    audio=waveform,
                    f0_up_key=pitch,
                    f0_method=f0_method,
                    file_index=(
                        (index_path or "").strip().strip('"').strip("\n").strip('"').strip().replace("trained", "added")
                    ),
                    index_rate=index_rate,
                    pitch_guidance=self.use_f0,
                    filter_radius=filter_radius,
                    volume_envelope=volume_envelope,
                    version=self.version,
                    protect=protect,
                    hop_length=hop_length,
                    energy_use=self.energy,
                    f0_autotune=f0_autotune,
                    f0_autotune_strength=f0_autotune_strength,
                    proposal_pitch=proposal_pitch,
                    proposal_pitch_threshold=proposal_pitch_threshold
                )
            ) for waveform, start, end in chunks
        ]

        audio_output = restore(
            converted_chunks,
            total_len=len(audio),
            dtype=converted_chunks[0][2].dtype
        ) if split_audio else converted_chunks[0][2]

        output_sr = self.tgt_sr
        if resample_sr > 0 and resample_sr != output_sr:
            audio_output = librosa.resample(audio_output, orig_sr=output_sr, target_sr=resample_sr, res_type="soxr_vhq")
            output_sr = resample_sr

        if clean_audio:
            from rvc.tools.noisereduce import reduce_noise
            audio_output = reduce_noise(
                y=audio_output,
                sr=output_sr,
                prop_decrease=clean_strength,
                device=self.device
            )

        sf.write(audio_output_path, audio_output, output_sr, format=export_format)

    def cleanup(self):
        """Release the models and GPU memory."""
        self.net_g = self.vc = self.hubert_model = None
        clear_gpu_cache()
