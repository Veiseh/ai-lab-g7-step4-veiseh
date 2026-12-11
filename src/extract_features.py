"""Extract reproducible time-domain, spectral, and MFCC features from WAV audio.

Uses only the Python standard library (`wave`, `csv`) and `numpy` so feature
extraction runs identically on Linux, macOS, and Windows without librosa or
ffmpeg dependencies.
"""

from __future__ import annotations

import argparse
import csv
import wave
from pathlib import Path

import numpy as np

FRAME_SIZE = 2048
HOP_SIZE = 512
N_MELS = 26
N_MFCC = 13
SEGMENT_SECONDS = 3.0
NUM_SEGMENTS = 10

BASIC_FEATURE_NAMES = [
    "zcr_mean",
    "rms_mean",
    "spectral_centroid_mean",
    "spectral_rolloff_mean",
]

FULL_FEATURE_NAMES = [
    "zcr_mean",
    "zcr_std",
    "rms_mean",
    "rms_std",
    "spectral_centroid_mean",
    "spectral_centroid_std",
    "spectral_bandwidth_mean",
    "spectral_bandwidth_std",
    "spectral_rolloff_mean",
    "spectral_rolloff_std",
    "spectral_flatness_mean",
    "spectral_flatness_std",
    "low_band_ratio_mean",
    "mid_band_ratio_mean",
    "high_band_ratio_mean",
    *[f"mfcc_{i}_mean" for i in range(1, N_MFCC + 1)],
]


def load_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file and return a float64 mono waveform in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes in {path}")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    return data, sample_rate


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Build a triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    low_mel = _hz_to_mel(0.0)
    high_mel = _hz_to_mel(sr / 2.0)
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    n_freqs = n_fft // 2 + 1
    fbank = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(left, center):
                if 0 <= k < n_freqs:
                    fbank[m - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, right):
                if 0 <= k < n_freqs:
                    fbank[m - 1, k] = (right - k) / (right - center)
    return fbank


def _dct_ii_matrix(n_mfcc: int, n_mels: int) -> np.ndarray:
    """Orthonormal Type-II DCT transform matrix of shape (n_mfcc, n_mels)."""
    n = np.arange(n_mels, dtype=np.float64)[None, :]
    k = np.arange(n_mfcc, dtype=np.float64)[:, None]
    mat = np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * n_mels))
    mat[0, :] *= np.sqrt(1.0 / n_mels)
    mat[1:, :] *= np.sqrt(2.0 / n_mels)
    return mat


def extract_signal_features(signal: np.ndarray, sr: int) -> dict[str, float]:
    """Compute time-domain, spectral, and MFCC summary features for an audio clip."""
    if len(signal) < FRAME_SIZE:
        signal = np.pad(signal, (0, FRAME_SIZE - len(signal)))

    n_frames = 1 + (len(signal) - FRAME_SIZE) // HOP_SIZE
    idx = np.arange(FRAME_SIZE)[None, :] + (np.arange(n_frames) * HOP_SIZE)[:, None]
    frames = signal[idx]  # (n_frames, FRAME_SIZE)

    # Time-domain features
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    # Windowed STFT magnitude & power spectra
    window = np.hanning(FRAME_SIZE)
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    mag = np.abs(spec)
    power = (mag * mag) / FRAME_SIZE
    freqs = np.fft.rfftfreq(FRAME_SIZE, d=1.0 / sr)

    mag_sum = np.sum(mag, axis=1) + 1e-12
    centroid = np.sum(mag * freqs[None, :], axis=1) / mag_sum
    bandwidth = np.sqrt(
        np.sum(mag * ((freqs[None, :] - centroid[:, None]) ** 2), axis=1) / mag_sum
    )

    # 85% spectral rolloff
    cumsum_mag = np.cumsum(mag, axis=1)
    rolloff_thresh = 0.85 * cumsum_mag[:, -1:]
    rolloff_idx = np.argmax(cumsum_mag >= rolloff_thresh, axis=1)
    rolloff = freqs[rolloff_idx]

    # Spectral flatness: geometric mean / arithmetic mean of power spectrum
    eps = 1e-12
    geo_mean = np.exp(np.mean(np.log(power + eps), axis=1))
    arith_mean = np.mean(power + eps, axis=1)
    flatness = geo_mean / arith_mean

    # Sub-band energy ratios
    total_power = np.sum(power, axis=1) + eps
    low_mask = freqs < 500.0
    mid_mask = (freqs >= 500.0) & (freqs < 2500.0)
    high_mask = freqs >= 2500.0
    low_ratio = np.sum(power[:, low_mask], axis=1) / total_power
    mid_ratio = np.sum(power[:, mid_mask], axis=1) / total_power
    high_ratio = np.sum(power[:, high_mask], axis=1) / total_power

    # MFCCs (26 Mel filters -> log energy -> 13 DCT-II coefficients)
    fbank = _mel_filterbank(sr, FRAME_SIZE, N_MELS)
    mel_energy = np.dot(power, fbank.T)
    log_mel = np.log(mel_energy + eps)
    dct_mat = _dct_ii_matrix(N_MFCC, N_MELS)
    mfccs = np.dot(log_mel, dct_mat.T)  # (n_frames, N_MFCC)
    mfcc_means = np.mean(mfccs, axis=0)

    feats: dict[str, float] = {
        "zcr_mean": float(np.mean(zcr)),
        "zcr_std": float(np.std(zcr)),
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_centroid_std": float(np.std(centroid)),
        "spectral_bandwidth_mean": float(np.mean(bandwidth)),
        "spectral_bandwidth_std": float(np.std(bandwidth)),
        "spectral_rolloff_mean": float(np.mean(rolloff)),
        "spectral_rolloff_std": float(np.std(rolloff)),
        "spectral_flatness_mean": float(np.mean(flatness)),
        "spectral_flatness_std": float(np.std(flatness)),
        "low_band_ratio_mean": float(np.mean(low_ratio)),
        "mid_band_ratio_mean": float(np.mean(mid_ratio)),
        "high_band_ratio_mean": float(np.mean(high_ratio)),
    }
    for i in range(N_MFCC):
        feats[f"mfcc_{i + 1}_mean"] = float(mfcc_means[i])

    return feats


def _load_split_map(processed_dir: Path) -> dict[str, str]:
    split_map: dict[str, str] = {}
    for split_name in ("train", "test"):
        csv_path = processed_dir / f"{split_name}.csv"
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    split_map[row["file_name"]] = split_name
    return split_map


def build_feature_tables(
    metadata_csv: Path,
    audio_root: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Extract 30-second track features and 3-second segment features to CSV."""
    split_map = _load_split_map(metadata_csv.parent)
    track_rows: list[dict[str, object]] = []
    segment_rows: list[dict[str, object]] = []

    with metadata_csv.open("r", encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))

    for rec in records:
        file_name = rec["file_name"]
        genre = rec["genre"]
        wav_path = audio_root / genre / file_name
        if not wav_path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {wav_path}. "
                "Provide --audio-root pointing to genres_original/."
            )

        signal, sr = load_wav_mono(wav_path)
        duration_sec = round(len(signal) / sr, 4)
        split_label = split_map.get(file_name, "unassigned")

        # Full 30s track features
        track_feats = extract_signal_features(signal, sr)
        track_rows.append(
            {
                "file_name": file_name,
                "genre": genre,
                "split": split_label,
                "sample_rate": sr,
                "duration_sec": duration_sec,
                **{k: round(v, 6) for k, v in track_feats.items()},
            }
        )

        # 10 non-overlapping 3-second segments (strictly inheriting parent track's split)
        seg_len = int(round(SEGMENT_SECONDS * sr))
        for seg_idx in range(NUM_SEGMENTS):
            start = seg_idx * seg_len
            end = start + seg_len
            if end > len(signal):
                seg = signal[start:]
            else:
                seg = signal[start:end]
            seg_feats = extract_signal_features(seg, sr)
            segment_rows.append(
                {
                    "segment_id": f"{file_name}#seg{seg_idx:02d}",
                    "file_name": file_name,
                    "segment_index": seg_idx,
                    "genre": genre,
                    "split": split_label,
                    **{k: round(v, 6) for k, v in seg_feats.items()},
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_30s = output_dir / "features_30s.csv"
    out_3s = output_dir / "features_3s.csv"

    track_fields = [
        "file_name",
        "genre",
        "split",
        "sample_rate",
        "duration_sec",
        *FULL_FEATURE_NAMES,
    ]
    with out_30s.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=track_fields)
        writer.writeheader()
        writer.writerows(track_rows)

    seg_fields = [
        "segment_id",
        "file_name",
        "segment_index",
        "genre",
        "split",
        *FULL_FEATURE_NAMES,
    ]
    with out_3s.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=seg_fields)
        writer.writeheader()
        writer.writerows(segment_rows)

    return out_30s, out_3s


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Extract acoustic features (30s tracks & 3s segments) from GTZAN WAV files."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=repo_root / "data" / "processed" / "metadata.csv",
        help="Path to metadata.csv",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=repo_root / "data" / "genres_original",
        help="Path to genres_original/ directory containing genre subfolders",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "data" / "processed",
        help="Directory to write features_30s.csv and features_3s.csv",
    )
    args = parser.parse_args()

    out_30s, out_3s = build_feature_tables(args.metadata, args.audio_root, args.output_dir)
    print(f"Extracted 30s track features -> {out_30s}")
    print(f"Extracted 3s segment features -> {out_3s}")


if __name__ == "__main__":
    main()
