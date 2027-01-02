"""UVR: vocal / instrumental separation, usable on its own.

    from uvr import separate, Separator, UVRPipeline

    separate("song.mp3")                          # vocals + instrumental
    Separator("bs_roformer").separate("song.mp3")
    UVRPipeline().run("song.mp3", "stems")        # + lead, backing, de-reverbed lead
"""

from uvr.models_list import DEFAULT_PRESET, PRESETS
from uvr.pipeline import UVRPipeline
from uvr.separator import Separator, separate

__all__ = ["Separator", "UVRPipeline", "separate", "PRESETS", "DEFAULT_PRESET"]
