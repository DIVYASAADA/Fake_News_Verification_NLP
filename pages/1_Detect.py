import os
import tempfile
import streamlit as st
from src import extract, source_check, ui

ui.setup("Detect", "🔍")
st.title("🔍 Analyse news content")
st.caption("Choose the type of content. It is converted to text, its factual claims are extracted, and each claim is checked against evidence.")

tab_text, tab_img, tab_pdf, tab_vid = st.tabs(["📝 Text / Link", "🖼️ Image / Newspaper", "📄 PDF", "🎬 Video"])


def guarded(fn, *args):
    try:
        return fn(*args)
    except extract.ExtractError as e:
        st.error(str(e))
        return None


def get_youtube(link):
    """Transcript if possible; if YouTube blocks it, fall back to the video's headline + channel."""
    meta = extract.youtube_meta(link)
    try:
        text = extract.from_youtube(link)
        if meta["title"]:
            text = meta["title"] + ". " + text
        return text, meta
    except extract.ExtractError as e:
        if meta["title"]:
            st.info("YouTube blocked the transcript on this internet connection, so the headline and channel were "
                    "checked instead. For a deeper check, paste the transcript in the Video tab.")
            text = (f"Video headline: {meta['title']}. Published by the YouTube channel {meta['channel']}. "
                    "The full transcript was not available, so judge the claims made in the headline.")
            return text, meta
        st.error(str(e))
        return None, meta


with tab_text:
    raw = st.text_area("Paste the news text, or a web / YouTube link", height=220,
                       placeholder="Paste an article here, or a link such as https://…", key="raw")
    if st.button("Analyse", type="primary", key="b_text"):
        raw = raw.strip()
        if not raw:
            st.warning("Please paste some text or a link first.")
        elif extract.is_url(raw):
            kind = "YouTube link" if extract.is_youtube(raw) else "Web link"
            with st.spinner("Fetching content…"):
                if kind == "YouTube link":
                    text, meta = get_youtube(raw)
                else:
                    text = guarded(extract.from_url, raw)
                    meta = {"source_rating": source_check.rate(raw)}
            if text:
                ui.analyse_and_show(text, kind, raw, meta)
        else:
            ui.analyse_and_show(raw, "Text", raw)

with tab_img:
    st.caption("The text in the picture is read with OCR and its claims are verified. The picture itself "
               "(edited or reused photo) is not analysed; see the About page.")
    img = st.file_uploader("Upload a photo or newspaper clipping", type=["png", "jpg", "jpeg", "webp"], key="img")
    if img:
        st.image(img, width=420)
    if st.button("Analyse", type="primary", key="b_img"):
        if not img:
            st.warning("Please upload an image first.")
        else:
            with st.spinner("Reading text from the image (OCR)…"):
                text = guarded(extract.from_image, img)
            if text:
                ui.analyse_and_show(text, "Image", img.name)

with tab_pdf:
    pdf = st.file_uploader("Upload a PDF", type=["pdf"], key="pdf")
    if st.button("Analyse", type="primary", key="b_pdf"):
        if not pdf:
            st.warning("Please upload a PDF first.")
        else:
            with st.spinner("Reading the PDF…"):
                text = guarded(extract.from_pdf, pdf)
            if text:
                ui.analyse_and_show(text, "PDF", pdf.name)

with tab_vid:
    st.write("Three ways to check a video. The first one that is filled in is used: "
             "**pasted transcript → YouTube link → uploaded file**.")
    pasted = st.text_area("Paste transcript (most reliable)", height=140, key="vtrans",
                          placeholder="YouTube: open the video, tap ... > Show transcript, copy the text and paste it here.")
    yt = st.text_input("YouTube link (also used to show the title and channel)",
                       placeholder="https://www.youtube.com/watch?v=…", key="yt")
    vid = st.file_uploader("…or upload a video / audio file", type=["mp4", "mov", "mkv", "mp3", "wav"], key="vid")
    if st.button("Analyse", type="primary", key="b_vid"):
        link = yt.strip()
        if pasted.strip():
            meta = extract.youtube_meta(link) if link else {}
            text = pasted.strip()
            if meta.get("title"):
                text = meta["title"] + ". " + text
            ui.analyse_and_show(text, "YouTube link" if link else "Video", link or "Pasted transcript", meta)
        elif link:
            with st.spinner("Fetching transcript…"):
                text, meta = get_youtube(link)
            if text:
                ui.analyse_and_show(text, "YouTube link", link, meta)
        elif vid:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(vid.name)[1]) as f:
                f.write(vid.getbuffer())
            with st.spinner("Transcribing speech (this can take a while)…"):
                text = guarded(extract.from_video_file, f.name)
            os.unlink(f.name)
            if text:
                ui.analyse_and_show(text, "Video", vid.name)
        else:
            st.warning("Paste a transcript, enter a YouTube link, or upload a file.")
