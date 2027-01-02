"""Unified command line: ``rvc convert | separate | cover | models``."""

import argparse
import sys

USAGE = """usage: rvc <command> [options]

commands:
  convert    voice conversion (default, so `rvc -i in.wav -m voice.pth` still works)
  separate   split a song into vocals + instrumental
  cover      separate, convert the vocals, and mix back
  models     browse separation models and their SDR scores

Run `rvc <command> -h` for the options of each command.
"""


def _separate(argv):
    p = argparse.ArgumentParser(prog="rvc separate")
    p.add_argument("-i", "--input", required=True)
    p.add_argument("-o", "--output_dir", default="separated")
    p.add_argument("--model_type")
    p.add_argument("--config_path")
    p.add_argument("--checkpoint")
    a = p.parse_args(argv)
    from rvc.separation import Separator
    sep = Separator(model_type=a.model_type, config_path=a.config_path, checkpoint=a.checkpoint)
    for stem, path in sep.separate(a.input, a.output_dir).items():
        print(f"{stem}: {path}")


def _cover(argv):
    p = argparse.ArgumentParser(prog="rvc cover")
    p.add_argument("-i", "--input", required=True, help="song file")
    p.add_argument("-m", "--model", required=True, help="RVC .pth model")
    p.add_argument("-o", "--output", default="cover.wav", help=".wav, .flac, .ogg or .mp3")
    p.add_argument("-idx", "--index")
    p.add_argument("-p", "--pitch", type=int, default=0)
    p.add_argument("-ir", "--index_rate", type=float, default=0.5)
    p.add_argument("-f0", "--f0_method", default="rmvpe")
    p.add_argument("--vocal_gain", type=float, default=0.0, help="dB")
    p.add_argument("--inst_gain", type=float, default=0.0, help="dB")
    p.add_argument("--keep_stems", metavar="DIR")
    a = p.parse_args(argv)
    from rvc.cover import make_cover
    make_cover(a.input, a.model, a.output, keep_stems=a.keep_stems,
               vocal_gain_db=a.vocal_gain, instrumental_gain_db=a.inst_gain,
               pitch=a.pitch, index_path=a.index, index_rate=a.index_rate,
               f0_method=a.f0_method)
    print(f"Cover saved to {a.output}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return
    command = argv[0]
    if command == "separate":
        _separate(argv[1:])
    elif command == "cover":
        _cover(argv[1:])
    elif command == "models":
        from rvc.separation.inference import proc_file
        proc_file(["--list_models", *argv[1:]])
    else:
        from rvc.infer.cli import main as convert_main
        sys.argv = ["rvc convert", *(argv[1:] if command == "convert" else argv)]
        convert_main()
