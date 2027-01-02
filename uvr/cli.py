"""``uvr`` command line."""

import argparse

from uvr.models_list import DEFAULT_PRESET, PRESETS


def main(argv=None):
    p = argparse.ArgumentParser(prog="uvr", description="Separate vocals and instrumentals.")
    p.add_argument("-i", "--input", help="audio file")
    p.add_argument("-o", "--output_dir", default="separated")
    p.add_argument("-m", "--model", default=DEFAULT_PRESET, choices=PRESETS)
    p.add_argument("--full", action="store_true",
                   help="vocals, instrumental, lead, backing and de-reverbed lead")
    p.add_argument("--no_karaoke", action="store_true", help="with --full: skip lead/backing")
    p.add_argument("--no_dereverb", action="store_true", help="with --full: skip de-reverb")
    p.add_argument("--device", help="cpu or cuda (default: auto)")
    p.add_argument("--model_type", help="custom model type")
    p.add_argument("--config_path", help="custom model config")
    p.add_argument("--checkpoint", help="custom model weights")
    p.add_argument("--list", action="store_true", help="list built-in models")
    a = p.parse_args(argv)

    if a.list:
        for name, info in PRESETS.items():
            print(f"{name:12} {info['url'].rsplit('/', 1)[-1]}")
        return
    if not a.input:
        p.error("-i/--input is required")

    if a.full:
        from uvr.pipeline import UVRPipeline
        paths = UVRPipeline(a.device, karaoke=not a.no_karaoke,
                            dereverb=not a.no_dereverb).run(a.input, a.output_dir)
    else:
        from uvr.separator import Separator
        paths = Separator(a.model, a.model_type, a.config_path, a.checkpoint,
                          device=a.device).separate(a.input, a.output_dir)
    for stem, path in paths.items():
        print(f"{stem}: {path}")


if __name__ == "__main__":
    main()
