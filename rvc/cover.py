"""AI cover: separate (UVR) -> convert lead vocals (RVC) -> effects -> mix."""

import hashlib
import os
import tempfile

import librosa
import numpy as np
import soundfile as sf

# Settings tuned for singing (same as AICoverGen); any of them can be overridden.
COVER_DEFAULTS = dict(index_rate=0.5, filter_radius=3, volume_envelope=0.25, protect=0.33)


def mix(tracks, output_path):
    """Mix ``[(path, gain_db), ...]``; the format follows the output extension."""
    total, sr = None, None
    for path, gain_db in tracks:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        sr = sr or rate
        if rate != sr:
            audio = librosa.resample(audio, orig_sr=rate, target_sr=sr, axis=0)
        if audio.shape[1] != 2:
            audio = np.repeat(audio.mean(1, keepdims=True), 2, axis=1)
        audio = audio * 10 ** (gain_db / 20)
        if total is None:
            total = audio
        else:
            if len(audio) > len(total):
                total, audio = audio, total
            total[:len(audio)] += audio
    peak = np.abs(total).max()
    if peak > 0.99:
        total *= 0.99 / peak
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sf.write(output_path, total, sr)
    return output_path


def mix_tracks(vocals_path, instrumental_path, output_path,
               vocal_gain_db=0.0, instrumental_gain_db=0.0):
    """Mix a vocal track over an instrumental."""
    return mix([(instrumental_path, instrumental_gain_db), (vocals_path, vocal_gain_db)],
               output_path)


def add_effects(input_path, output_path, room_size=0.15, wet=0.2, dry=0.8, damping=0.7):
    """High-pass, compressor and reverb for the converted vocals."""
    from pedalboard import Compressor, HighpassFilter, Pedalboard, Reverb

    board = Pedalboard([
        HighpassFilter(),
        Compressor(ratio=4, threshold_db=-15),
        Reverb(room_size=room_size, wet_level=wet, dry_level=dry, damping=damping),
    ])
    audio, sr = sf.read(input_path, dtype="float32", always_2d=True)
    sf.write(output_path, board(audio.T, sr).T, sr, subtype="FLOAT")
    return output_path


def shift_pitch(input_path, output_path, semitones):
    audio, sr = sf.read(input_path, dtype="float32", always_2d=True)
    shifted = librosa.effects.pitch_shift(audio.T, sr=sr, n_steps=semitones)
    sf.write(output_path, shifted.T, sr, subtype="FLOAT")
    return output_path


def download_song(url, folder):
    """Download the audio of a YouTube (or other yt-dlp supported) link."""
    try:
        import yt_dlp
    except ImportError as e:
        raise ImportError('Links need yt-dlp: pip install ".[youtube]"') from e
    options = {
        "format": "bestaudio",
        "outtmpl": os.path.join(folder, "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
    return os.path.join(folder, f"{info['id']}.wav")


def _is_url(song):
    return song.startswith(("http://", "https://"))


def _song_id(path):
    digest = hashlib.blake2b()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()[:11]


def cover_song(rvc, pipeline, song, output_path="cover.wav", *, keep_stems=None,
               vocal_gain_db=0.0, backup_gain_db=0.0, instrumental_gain_db=0.0,
               pitch_all=0, reverb_room_size=0.15, reverb_wet=0.2, reverb_dry=0.8,
               reverb_damping=0.7, **options):
    """Full cover pipeline. Use :meth:`rvc.RVC.cover` or :func:`make_cover`.

    ``pitch`` (in ``options``) moves only the new voice, ``pitch_all`` moves the
    whole song; both are semitones. With ``keep_stems`` the separated stems are
    cached per song and reused on the next run.
    """
    options = {**COVER_DEFAULTS, **options, "export_format": "wav"}
    options["pitch"] = options.get("pitch", 0) + pitch_all

    with tempfile.TemporaryDirectory() as tmp:
        if _is_url(song):
            song = download_song(song, tmp)
        work = keep_stems or tmp
        settings = f"{int(pipeline.karaoke)}{int(pipeline.dereverb)}"
        stem_dir = os.path.join(work, f"{_song_id(song)}_{settings}")
        stems = pipeline.run(song, stem_dir, reuse=bool(keep_stems))

        converted = os.path.join(tmp, "converted.wav")
        rvc.convert(stems["lead_dry"], converted, **options)
        vocals = add_effects(converted, os.path.join(tmp, "vocals.wav"),
                             reverb_room_size, reverb_wet, reverb_dry, reverb_damping)

        backing_tracks = [("instrumental", -7 + instrumental_gain_db)]
        if "backing" in stems:
            backing_tracks.append(("backing", -6 + backup_gain_db))
        tracks = [(vocals, -4 + vocal_gain_db)]
        for name, gain in backing_tracks:
            path = stems[name]
            if pitch_all:
                path = shift_pitch(path, os.path.join(tmp, f"{name}_shifted.wav"), pitch_all)
            tracks.append((path, gain))
        return mix(tracks, output_path)


def make_cover(song, model_path, output_path="cover.wav", *, config=None, index=None, **options):
    """One-shot version of :meth:`rvc.RVC.cover`."""
    from rvc.infer.infer import RVC

    if not _is_url(song) and not os.path.isfile(song):
        raise FileNotFoundError(f"Song not found: {song}")
    with RVC(model_path, config, index=index) as rvc:
        return rvc.cover(song, output_path, **options)
