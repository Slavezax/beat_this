#!/usr/bin/env python3
"""
Utility script that mirrors the Colab sonification snippet for Beat This!.

Given an input audio file, it runs the beat tracker, renders beat and downbeat
click tracks (at different frequencies so they can be distinguished), and
exports the summed signal to disk.  The defaults match the notebook example:
- average stereo files to mono
- skip downbeats from the beat-only click track
- use 1 kHz clicks for beats, 1.5 kHz for downbeats
"""
from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from beat_this.inference import File2Beats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Beat This! on an audio file and mix beat/downbeat clicks with the audio, "
            "mirroring the sonification cell from the Colab notebook."
        )
    )
    parser.add_argument("audio", type=Path, help="Path to the input audio file.")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Destination for the metronome-mixed audio. Defaults to <audio>_metronome.wav next to the source file.",
    )
    parser.add_argument(
        "--checkpoint",
        default="final0",
        help="Checkpoint name/path/url passed to File2Beats (defaults to final0).",
    )
    parser.add_argument(
        "--device", default="cpu", help="Device identifier understood by PyTorch (default: cpu)."
    )
    parser.add_argument(
        "--dbn",
        action="store_true",
        help="Enable the DBN-based post-processing (matches CLI/File2Beats default: False).",
    )
    parser.add_argument(
        "--float16",
        action="store_true",
        help="Run inference in float16. Useful on GPU when flash attention is available.",
    )
    parser.add_argument(
        "--beat-freq",
        type=float,
        default=1000.0,
        help="Frequency in Hz for the beat click track (default: 1000).",
    )
    parser.add_argument(
        "--downbeat-freq",
        type=float,
        default=1500.0,
        help="Frequency in Hz for the downbeat click track (default: 1500).",
    )
    parser.add_argument(
        "--beat-gain",
        type=float,
        default=0.8,
        help="Linear gain applied to the beat click track before mixing (default: 0.8).",
    )
    parser.add_argument(
        "--downbeat-gain",
        type=float,
        default=1.0,
        help="Linear gain applied to the downbeat click track before mixing (default: 1.0).",
    )
    parser.add_argument(
        "--click-duration",
        type=float,
        default=None,
        help="Override the click length passed to librosa.clicks (seconds). Defaults to librosa's 100 ms.",
    )
    parser.add_argument(
        "--normalize-target",
        type=float,
        default=0.98,
        help="If the mixed signal exceeds this peak, it is scaled down to avoid clipping (default: 0.98).",
    )
    parser.add_argument(
        "--skip-normalize",
        action="store_true",
        help="Disable normalization. The mixed signal will be clipped to [-1, 1] if needed.",
    )
    return parser.parse_args()


def _default_output_path(audio_path: Path) -> Path:
    return audio_path.with_name(f"{audio_path.stem}_metronome.wav")


def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return audio.mean(axis=1)
    raise ValueError(f"Unsupported audio shape {audio.shape}; expected mono or stereo data.")


def _beats_without_downbeats(beats: np.ndarray, downbeats: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    if beats.size == 0 or downbeats.size == 0:
        return beats
    comparison = np.isclose(beats[:, None], downbeats[None, :], atol=tol)
    mask = ~np.any(comparison, axis=1)
    return beats[mask]


def _click_track(times: np.ndarray, *, sr: int, length: int, freq: float, duration: float | None) -> np.ndarray:
    if times.size == 0:
        return np.zeros(length, dtype=np.float32)
    kwargs = dict(sr=sr, click_freq=freq, length=length)
    if duration is not None:
        kwargs["click_duration"] = duration
    clicks = librosa.clicks(times=times.tolist(), **kwargs)
    return clicks.astype(np.float32, copy=False)


def _mix_with_clicks(
    audio: np.ndarray,
    beats: np.ndarray,
    downbeats: np.ndarray,
    *,
    sr: int,
    beat_freq: float,
    downbeat_freq: float,
    beat_gain: float,
    downbeat_gain: float,
    click_duration: float | None,
    normalize_target: float,
    skip_normalize: bool,
) -> np.ndarray:
    beats = np.asarray(beats, dtype=np.float32)
    downbeats = np.asarray(downbeats, dtype=np.float32)
    beats_only = _beats_without_downbeats(beats, downbeats)
    beat_clicks = _click_track(
        beats_only, sr=sr, length=len(audio), freq=beat_freq, duration=click_duration
    )
    downbeat_clicks = _click_track(
        downbeats, sr=sr, length=len(audio), freq=downbeat_freq, duration=click_duration
    )
    mix = audio + beat_gain * beat_clicks + downbeat_gain * downbeat_clicks
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak == 0:
        return mix
    if skip_normalize:
        return np.clip(mix, -1.0, 1.0)
    if peak > normalize_target:
        mix = mix * (normalize_target / peak)
    return mix


def main() -> None:
    args = _parse_args()
    audio_path = args.audio.expanduser().resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    output_path = (
        args.output.expanduser().resolve() if args.output else _default_output_path(audio_path)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    file2beats = File2Beats(
        checkpoint_path=args.checkpoint, device=args.device, float16=args.float16, dbn=args.dbn
    )
    beats, downbeats = file2beats(str(audio_path))

    audio, sr = sf.read(str(audio_path))
    audio = _ensure_mono(np.asarray(audio, dtype=np.float32))

    mixed = _mix_with_clicks(
        audio,
        beats,
        downbeats,
        sr=sr,
        beat_freq=args.beat_freq,
        downbeat_freq=args.downbeat_freq,
        beat_gain=args.beat_gain,
        downbeat_gain=args.downbeat_gain,
        click_duration=args.click_duration,
        normalize_target=args.normalize_target,
        skip_normalize=args.skip_normalize,
    )
    sf.write(str(output_path), mixed, sr)
    print(f"Saved metronome mix to {output_path}")


if __name__ == "__main__":
    main()
