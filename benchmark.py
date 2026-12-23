import io
import re
import tarfile
import urllib.request
from pathlib import Path
from difflib import SequenceMatcher
from time import perf_counter

import numpy as np
import pandas as pd
import soundfile as sf
from faster_whisper import WhisperModel

SR = 16000
URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"

def load_clips(n=18):
    audio, texts = {}, {}
    with urllib.request.urlopen(URL, timeout=120) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if member.name.endswith(".trans.txt"):
                    for line in archive.extractfile(member).read().decode().splitlines():
                        key, text = line.split(" ", 1)
                        texts[key] = text
                elif member.name.endswith(".flac") and len(audio) < n:
                    key = member.name.rsplit("/", 1)[-1][:-5]
                    audio[key] = archive.extractfile(member).read()
                if len(audio) == n and all(key in texts for key in audio):
                    break
    if len(audio) != n or not all(key in texts for key in audio):
        raise ValueError("Not enough paired clips")
    clips = []
    for key, data in audio.items():
        wave, sr = sf.read(io.BytesIO(data), dtype="float32")
        assert sr == SR and wave.ndim == 1
        clips.append((wave, texts[key]))
    return clips

def make_recording(clips):
    pieces = [np.zeros(int(0.4 * SR), dtype="float32")]
    cursor = len(pieces[0])
    cues = []
    for wave, text in clips:
        start = cursor / SR
        pieces.append(wave)
        cursor += len(wave)
        cues.append({"text": text, "start": start, "end": cursor / SR})
        gap = np.zeros(int(0.6 * SR), dtype="float32")
        pieces.append(gap)
        cursor += len(gap)
    return np.concatenate(pieces), cues

def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())

def align_cues(cues, recognized):
    reference, owners = [], []
    for i, cue in enumerate(cues):
        tokens = words(cue["text"])
        reference.extend(tokens)
        owners.extend([i] * len(tokens))
    hyp, times = [], []
    for word in recognized:
        tokens = words(word.word)
        hyp.extend(tokens)
        times.extend([(word.start, word.end)] * len(tokens))
    hits = [[] for _ in cues]
    for block in SequenceMatcher(None, reference, hyp, autojunk=False).get_matching_blocks():
        for offset in range(block.size):
            hits[owners[block.a + offset]].append(times[block.b + offset])
    return [(min(t[0] for t in h), max(t[1] for t in h))
            if len(h) >= 2 else None for h in hits]

def run_benchmark(recordings, model_names=("tiny.en", "base.en", "small.en"), device="cpu"):
    rows = []
    for name in model_names:
        model = WhisperModel(name, device=device, compute_type="float16" if device == "cuda" else "int8")
        for rid, (wave, cues) in enumerate(recordings):
            start = perf_counter()
            segments, _ = model.transcribe(
                wave, language="en", beam_size=5, word_timestamps=True,
                condition_on_previous_text=False)
            segments = list(segments)
            elapsed = perf_counter() - start
            recognized = [w for seg in segments for w in (seg.words or [])]
            aligned = align_cues(cues, recognized)
            for cid, (cue, estimate) in enumerate(zip(cues, aligned)):
                shift = 0.8 + 0.25 * cid
                rows.append(dict(model=name, recording=rid, cue=cid,
                    true_start=cue["start"], true_end=cue["end"],
                    noisy_start=cue["start"] + shift, noisy_end=cue["end"] + shift,
                    pred_start=estimate[0] if estimate else np.nan,
                    pred_end=estimate[1] if estimate else np.nan,
                    seconds=elapsed if cid == 0 else 0.0))
        del model
    return pd.DataFrame(rows)

def summarize(rows):
    # Evaluate timing on cues aligned by every model for a fair comparison.
    good = rows.dropna(subset=["pred_start", "pred_end"])
    counts = good.groupby(["recording", "cue"])["model"].nunique()
    shared = counts[counts == rows["model"].nunique()].index
    common = good.set_index(["recording", "cue"]).loc[shared].reset_index()
    common["before_ms"] = 500 * (abs(common.noisy_start-common.true_start)
                               + abs(common.noisy_end-common.true_end))
    common["after_ms"] = 500 * (abs(common.pred_start-common.true_start)
                              + abs(common.pred_end-common.true_end))
    summary = common.groupby("model")[["before_ms", "after_ms"]].mean()
    summary["coverage"] = good.groupby("model").size() / rows.groupby("model").size()
    summary["seconds"] = rows.groupby("model").seconds.sum()
    return summary, common

def add_noise(recordings, snr_db=10, seed=42):
    rng = np.random.default_rng(seed)
    noisy = []
    for wave, cues in recordings:
        noise = rng.normal(size=wave.shape).astype("float32")
        signal_power = np.mean(wave ** 2)
        noise_power = np.mean(noise ** 2)
        scale = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
        noisy.append((wave + noise * scale, cues))
    return noisy


def preload_cuda_libraries():
    """Allow CTranslate2 to find NVIDIA wheels in Linux notebook environments."""
    import os
    if os.name != "posix":
        return []
    import ctypes
    import sys
    handles = []
    for pattern in ("nvidia/cublas/lib/libcublasLt.so.12",
                    "nvidia/cublas/lib/libcublas.so.12",
                    "nvidia/cudnn/lib/libcudnn.so.9"):
        path = next((p for root in map(Path, sys.path) for p in root.glob(pattern)), None)
        if path:
            handles.append(ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL))
    return handles


def detection_metrics(common):
    from sklearn.metrics import precision_recall_fscore_support
    flags = common.copy()
    flags["shift"] = flags["cue"].map({0: 0.0, 1: 0.8, 2: 1.05})
    flags["actual"] = flags["shift"] > 0.4
    flags["estimated"] = ((flags.pred_start-flags.true_start-flags["shift"]).abs()
                          + (flags.pred_end-flags.true_end-flags["shift"]).abs()) / 2 > 0.4
    scores = []
    for name, group in flags.groupby("model"):
        p, r, f, _ = precision_recall_fscore_support(
            group.actual, group.estimated, average="binary", zero_division=0)
        scores.append(dict(model=name, precision=p, recall=r, detection_f1=f))
    return pd.DataFrame(scores).set_index("model")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Compare subtitle boundary alignment")
    parser.add_argument("--clips", type=int, default=210)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--noise-snr", type=float, default=10)
    args = parser.parse_args()
    if args.clips < 3 or args.clips % 3:
        parser.error("--clips must be a positive multiple of 3")
    cuda_handles = preload_cuda_libraries() if args.device == "cuda" else []
    clips = load_clips(args.clips)
    recordings = [make_recording(clips[i:i+3]) for i in range(0, len(clips), 3)]
    all_rows, summaries = [], []
    for condition, waves in [("clean", recordings), ("noise", add_noise(recordings, args.noise_snr))]:
        rows = run_benchmark(waves, device=args.device)
        summary, common = summarize(rows)
        summary = summary.join(detection_metrics(common))
        rows["condition"] = condition
        summary["condition"] = condition
        all_rows.append(rows)
        summaries.append(summary.reset_index())
    results = pd.concat(all_rows, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    print(summary.to_string(index=False))
    results.to_csv("synclens_cues.csv", index=False)
    summary.to_csv("synclens_summary.csv", index=False)


if __name__ == "__main__":
    main()


