"""Align English SRT cues to audio using Whisper word timestamps."""
import argparse
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


@dataclass
class Cue:
    start: float
    end: float
    text: str


TIME = r"(\d{2,}):(\d{2}):(\d{2})[,.](\d{3})"
TIMELINE = re.compile(r"^" + TIME + r"\s*-->\s*" + TIME + r"\s*$")
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?", re.I)


def parse_time(parts):
    h, m, s, ms = map(int, parts)
    if m >= 60 or s >= 60:
        raise ValueError("Invalid SRT timestamp")
    return h * 3600 + m * 60 + s + ms / 1000


def parse_srt(text):
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("SRT is empty")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        if lines and lines[0].strip().isdigit():
            lines = lines[1:]
        match = TIMELINE.fullmatch(lines[0].strip()) if lines else None
        if not match or len(lines) < 2:
            raise ValueError("Invalid SRT block")
        start, end = parse_time(match.groups()[:4]), parse_time(match.groups()[4:])
        body = "\n".join(lines[1:]).strip()
        if end <= start or not body:
            raise ValueError("SRT cue must have text and a positive duration")
        if cues and start < cues[-1].start:
            raise ValueError("SRT cues must be ordered by start time")
        cues.append(Cue(start, end, body))
    return cues


def format_time(value):
    ms = max(0, round(value * 1000))
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def format_srt(cues):
    return "\n\n".join(
        f"{i}\n{format_time(c.start)} --> {format_time(c.end)}\n{c.text}"
        for i, c in enumerate(cues, 1)
    ) + "\n"


def align_cues(cues, words, min_coverage=0.6):
    """Match transcript tokens in order. Keep original times for uncertain cues."""
    reference, owners = [], []
    for i, cue in enumerate(cues):
        tokens = TOKEN.findall(cue.text.lower())
        reference.extend(tokens)
        owners.extend([i] * len(tokens))
    hypothesis, times = [], []
    for word in words:
        tokens = TOKEN.findall(word.word.lower())
        hypothesis.extend(tokens)
        times.extend([(word.start, word.end)] * len(tokens))
    hits = [[] for _ in cues]
    for block in SequenceMatcher(None, reference, hypothesis, autojunk=False).get_matching_blocks():
        for offset in range(block.size):
            hits[owners[block.a + offset]].append(times[block.b + offset])
    lengths = [owners.count(i) for i in range(len(cues))]
    corrected, report = [], []
    for i, (cue, matched) in enumerate(zip(cues, hits)):
        coverage = len(matched) / lengths[i] if lengths[i] else 0.0
        ok = bool(matched) and coverage >= min_coverage and (len(matched) >= 2 or lengths[i] == 1)
        start = min(t[0] for t in matched) if ok else cue.start
        end = max(t[1] for t in matched) if ok else cue.end
        if end <= start or (corrected and start < corrected[-1].start):
            start, end, ok = cue.start, cue.end, False
        corrected.append(Cue(start, end, cue.text))
        report.append(dict(cue=i + 1, original_start=cue.start, original_end=cue.end,
                           corrected_start=start, corrected_end=end,
                           shift_seconds=start - cue.start, coverage=coverage,
                           status="aligned" if ok else "review"))
    return corrected, report


def transcribe_audio(path, model_name="tiny.en", device="cpu"):
    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device=device,
                         compute_type="float16" if device == "cuda" else "int8")
    segments, _ = model.transcribe(str(path), language="en", word_timestamps=True,
                                   condition_on_previous_text=False)
    return [word for segment in segments for word in (segment.words or [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--srt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("Output already exists; choose a new path")
    cues = parse_srt(Path(args.srt).read_text(encoding="utf-8-sig"))
    corrected, report = align_cues(cues, transcribe_audio(args.audio, args.model, args.device))
    Path(args.output).write_text(format_srt(corrected), encoding="utf-8")
    print(f"Saved {args.output}; {sum(r['status'] == 'review' for r in report)} cues need review")


if __name__ == "__main__":
    main()
