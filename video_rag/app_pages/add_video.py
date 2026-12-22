"""Add a video: upload a file or give a YouTube link. Uses Person A's ingestion code (Whisper, cleaning, chunking)
and Person B's search data, so the new video is searchable on the Ask page straight away."""
import re

import pandas as pd
import streamlit as st

import app_core as core

EXTS = ["mp4", "mkv", "mov", "webm", "avi", "m4v", "mp3", "wav", "m4a", "aac", "ogg", "flac"]


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._ -]", "_", name)


def file_panel(team):
    """The drop zone. Used on the Add page and on the Ask page (when there is no video yet)."""
    up = st.file_uploader("Drop a video or audio file here (any file, not only the ones in the repository)",
                          type=EXTS, key="add_file")
    c1, c2 = st.columns(2)
    size = c1.selectbox("Whisper model", ["tiny", "base", "small"], index=1, key="add_whisper",
                        help="Bigger is more accurate but slower. On a computer without a GPU use tiny or base.")
    visuals = c2.checkbox("Index the pictures (key frames with CLIP)", value=team.visuals_on, disabled=not team.visuals_on,
                          key="add_visuals", help="Only for video files. Adds a few minutes.")
    captions = st.checkbox("Also describe each key frame in words (BLIP, slow, downloads a model)", value=False,
                           key="add_captions", disabled=not visuals)
    if st.button("Process the file", type="primary", disabled=up is None, key="add_file_go"):
        (core.WS_DATA / "media").mkdir(parents=True, exist_ok=True)
        dest = core.WS_DATA / "media" / _safe_name(up.name)
        dest.write_bytes(up.getbuffer())
        run(team, lambda log: core.ingest_local_file(team, dest, whisper_size=size, with_visuals=visuals,
                                                     with_captions=captions, log=log))


def render(team, S):
    st.title("Add a video or a podcast")
    st.write("Drop your own video or audio file. It goes through the same steps as the team's videos: transcription, "
             "cleaning, chunking, embeddings and (for video files) key frames. Then you can ask questions about it on the Ask page.")

    notice = core.pop_add_notice()
    if notice:
        st.success(f"Added '{notice['title']}': {notice['minutes']} minutes, {notice['chunks']} chunks"
                   + (f", {notice['key_frames']} key frames" if notice["key_frames"] else "") + ".")
        if notice.get("note"):
            st.warning(notice["note"])
        st.button("Ask questions about it", type="primary", on_click=core.go_to, args=("Ask",), key="add_go_ask")
        st.session_state["pending_scope"] = notice["video_id"]

    tab_file, tab_yt = st.tabs(["Upload a file", "YouTube link"])

    with tab_file:
        file_panel(team)

    with tab_yt:
        url = st.text_input("YouTube link", key="add_url", placeholder="https://www.youtube.com/watch?v=...")
        size_y = st.selectbox("Whisper model (only used when the video has no captions)", ["tiny", "base", "small"],
                              index=1, key="add_whisper_yt")
        yt_visuals = st.checkbox("Also index the pictures (downloads a small version of the video with yt-dlp)",
                                 value=team.visuals_on, disabled=not team.visuals_on, key="add_yt_visuals",
                                 help="Needed if you want to ask about what is shown on screen and see key frames in the evidence.")
        yt_captions = st.checkbox("Also describe each key frame in words (BLIP, slow, downloads a model)", value=False,
                                  key="add_yt_captions", disabled=not yt_visuals,
                                  help="Gives the model text about what is on screen. Good for trailers and slide-heavy videos.")
        st.caption("First the video's own captions are used (fast). If there are none, or YouTube blocks this computer, "
                   "the app tries the audio with yt-dlp and Whisper. If that fails too, download the video yourself and "
                   "use the upload tab. Adding the same link again replaces the old version.")
        if st.button("Process the link", type="primary", disabled=not url.strip(), key="add_url_go"):
            run(team, lambda log: core.ingest_youtube(team, url.strip(), whisper_size=size_y,
                                                      with_visuals=yt_visuals, with_captions=yt_captions, log=log))

    st.markdown("---")
    st.subheader("Videos in this session")
    rows = core.list_videos(team)
    if rows:
        st.dataframe(pd.DataFrame(rows).drop(columns=["video_id"]), hide_index=True)
    with st.expander("Start over"):
        st.write("Deletes the videos you added and Person A's copied data, then copies it again. "
                 "The teammates' original files are never changed.")
        if st.button("Reset the workspace", key="reset_ws"):
            core.reset_workspace()
            st.rerun()


def run(team, job):
    with st.status("Working ...", expanded=True) as status:
        try:
            result = job(lambda msg: st.write(msg))
        except Exception as e:
            status.update(label="Something went wrong", state="error")
            st.error(str(e))
            if "faster_whisper" in str(e) or "No module named" in str(e):
                st.info("Install the missing package, for example `pip install faster-whisper`, and try again.")
            return
        status.update(label="Done", state="complete")
    core.notify_added(result)       # the page shows the result and the Ask page selects this video
    st.rerun()