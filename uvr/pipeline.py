"""The AI-cover separation chain (same method as AICoverGen).

1. Voc_FT       song          -> vocals, instrumental
2. KARA_2       vocals        -> lead, backing
3. Reverb_HQ    lead          -> dry lead
4. Inst_HQ_4    instrumental  -> cleaner instrumental
"""

import os

from uvr.files import load_stereo, save
from uvr.separator import Separator

STEMS = ("vocals", "instrumental", "lead", "backing", "lead_dry")


class UVRPipeline:
    """Models are released after each step to keep memory low.

    Pass ``keep_loaded=True`` to keep them in memory for many songs
    (needs several GB of extra RAM / VRAM).
    """

    def __init__(self, device=None, models_dir=None, karaoke=True, dereverb=True,
                 clean_instrumental=True, vocals_model="voc_ft", keep_loaded=False):
        self.keep_loaded = keep_loaded
        self.device, self.models_dir = device, models_dir
        self.karaoke, self.dereverb = karaoke, dereverb
        self.clean_instrumental = clean_instrumental
        self.vocals_model = vocals_model
        self._loaded = {}

    def _separate(self, preset, mix):
        model = self._loaded.get(preset) or Separator(preset, device=self.device,
                                                      models_dir=self.models_dir)
        if self.keep_loaded:
            self._loaded[preset] = model
        return model.process(mix)

    def run(self, song_path, output_dir="stems", reuse=False):
        """Return ``{stem: path}``. ``backing`` is absent when ``karaoke=False``.

        With ``reuse=True`` existing results in ``output_dir`` are returned as is;
        only use it for a folder dedicated to this song and these settings.
        """
        wanted = [s for s in STEMS if s != "backing" or self.karaoke]
        paths = {s: os.path.join(output_dir, f"{s}.wav") for s in wanted}
        if reuse and all(os.path.isfile(p) for p in paths.values()):
            return paths

        first = self._separate(self.vocals_model, load_stereo(song_path))
        vocals, instrumental = first["vocals"], first["instrumental"]
        result = {"vocals": vocals, "lead": vocals}
        if self.karaoke:
            split = self._separate("karaoke", vocals)
            result["lead"], result["backing"] = split["lead"], split["backing"]
        result["lead_dry"] = result["lead"]
        if self.dereverb:
            result["lead_dry"] = self._separate("dereverb", result["lead"])["dry"]
        if self.clean_instrumental:
            instrumental = self._separate("inst_hq", instrumental)["instrumental"]
        result["instrumental"] = instrumental
        return {s: save(paths[s], result[s]) for s in wanted}
