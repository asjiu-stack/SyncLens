import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from sync import align_cues, format_srt, parse_srt, transcribe_audio

st.set_page_config(page_title="SyncLens", page_icon="🎧", layout="wide")
st.title("🎧 SyncLens")
st.caption("English subtitle timing review and SRT correction")


@st.cache_resource
def load_model(name, device):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device=device,
                        compute_type="float16" if device == "cuda" else "int8")


audio = st.file_uploader("Audio or video", type=["wav", "mp3", "m4a", "mp4", "flac", "ogg"])
srt = st.file_uploader("English SRT", type=["srt"])
col1, col2 = st.columns(2)
name = col1.selectbox("Whisper model", ["tiny.en", "base.en", "small.en"])
device = col2.selectbox("Device", ["cpu", "cuda"])

if st.button("Analyze and correct", disabled=not (audio and srt)):
    try:
        cues = parse_srt(srt.getvalue().decode("utf-8-sig"))
        with st.spinner("Transcribing and aligning…"):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / ("input" + Path(audio.name).suffix.lower())
                path.write_bytes(audio.getvalue())
                model = load_model(name, device)
                segments, _ = model.transcribe(str(path), language="en", word_timestamps=True,
                                               condition_on_previous_text=False)
                words = [word for segment in segments for word in (segment.words or [])]
        corrected, report = align_cues(cues, words)
        table = pd.DataFrame(report)
        st.metric("Cues requiring review", int((table.status == "review").sum()))
        st.subheader("Timing shifts")
        st.line_chart(table.set_index("cue")[["shift_seconds"]])
        st.dataframe(table, use_container_width=True)
        st.download_button("Download corrected SRT", format_srt(corrected),
                           file_name="synclens_corrected.srt", mime="text/plain")
        st.download_button("Download review report", table.to_csv(index=False),
                           file_name="synclens_report.csv", mime="text/csv")
        st.info("Review low-coverage cues manually. Original times are retained when matching is uncertain.")
    except (ValueError, UnicodeError, RuntimeError, OSError) as exc:
        st.error(str(exc))
