"""Explore a video: transcript, search inside it, chunks, key frames, play any moment."""
import pandas as pd
import streamlit as st

import app_core as core

fmt = core.fmt


def render(team, S):
    st.title("Explore a video")
    vids = core.list_videos(team, active_only=True)
    if not vids:
        st.info("No videos yet. Add one on the 'Add a video' page (the team's sample videos can be switched on in the sidebar).")
        st.button("Go to 'Add a video'", on_click=core.go_to, args=("Add a video",), key="explore_go_add")
        return
    labels = {f"{v['title']} ({v['minutes']} min, {v['set']})": v for v in vids}
    v = labels[st.selectbox("Video", list(labels), key="explore_video")]
    vid = v["video_id"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Length", f"{v['minutes']} min")
    c2.metric("Topic", v["topic"] or "-")
    c3.metric("Source", v["origin"])
    chunks = [c for c in team.data.chunks if c["video_id"] == vid]
    c4.metric("Chunks", len(chunks))

    segs = team.ns["get_segments"](vid)
    tab_t, tab_c, tab_f = st.tabs(["Transcript", "Chunks (what the search sees)", "Key frames"])

    with tab_t:
        st.caption("The cleaned transcript from Person A (broken caption lines merged into sentences).")
        query = st.text_input("Find a word or phrase in this transcript", key="explore_find")
        hits = [s for s in segs if query.strip() and query.lower() in s["text"].lower()]
        if query.strip():
            st.write(f"{len(hits)} matches" + (" (showing the first 15)" if len(hits) > 15 else ""))
            for i, s in enumerate(hits[:15]):
                a, b = st.columns([6, 1])
                a.markdown(f"**{fmt(s['start'])}**  {s['text']}")
                if b.button("▶ Play", key=f"ex_hit_{i}"):
                    core.request_play(vid, s["start"], s["start"] + max(s["duration"], 20), f"{v['title']}, {fmt(s['start'])}")
        start_at = st.slider("Play from (seconds)", 0, max(1, int(v["minutes"] * 60)), 0, key="explore_t")
        if st.button("▶ Play from here", key="explore_play"):
            core.request_play(vid, start_at, start_at + 60, f"{v['title']}, {fmt(start_at)}")
        with st.container(height=420):
            for s in segs:
                st.markdown(f"`{fmt(s['start'])}`  {s['text']}")

    with tab_c:
        rows = [{"id": c["id"], "from": fmt(c["start"]), "to": fmt(c["end"]), "words": len(c["text"].split()),
                 "text": c["text"][:160] + ("..." if len(c["text"]) > 160 else ""),
                 "pictures": (c.get("visual") or "")[:80]} for c in chunks]
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    with tab_f:
        if not team.visuals_on:
            st.info("Picture search is off in this session.")
        else:
            T = team.ns["get_frame_table"]()
            idx = [i for i, x in enumerate(T["vid"]) if x == vid]
            if not idx:
                st.info("This video has no key frames (audio file, or the pictures were not indexed).")
            else:
                st.caption(f"{len(idx)} key frames (a frame is kept only when it looks different from the last kept one).")
                top = int(max(T["t"][idx])) + 1
                lo, hi = st.slider("Show frames between (seconds)", 0, top, (0, min(120, top)), key="explore_frames")
                shown = [i for i in idx if lo <= T["t"][i] <= hi][:12]
                for row in range(0, len(shown), 4):
                    cols = st.columns(4)
                    for col, i in zip(cols, shown[row:row + 4]):
                        p = core.resolve_frame(T["path"][i], vid)
                        if p:
                            col.image(str(p), caption=f"{fmt(T['t'][i])}: {T['caption'][i]}"[:70])
                            if col.button("▶", key=f"ex_fr_{i}"):
                                core.request_play(vid, T["t"][i], T["t"][i] + 30, f"{v['title']}, {fmt(T['t'][i])}")

    core.player_panel()
