"""Ask: the whole pipeline in one page (A's index -> B's moments -> C's cited answer or agent -> player).

Works on the videos YOU added. The team's sample videos only appear when you switch them on in the sidebar."""
import streamlit as st

import app_core as core
import person_c as pc


def render(team, S):
    st.title("Ask a question about your videos")

    notice = core.pop_add_notice()
    if notice:
        st.success(f"'{notice['title']}' is ready ({notice['minutes']} min, {notice['chunks']} chunks). Ask your question below.")
        if notice.get("note"):
            st.warning(notice["note"])

    vids = core.list_videos(team, active_only=True)
    if not vids:
        st.info("You have no videos yet. Drop a video or an audio file below (or use a YouTube link on the "
                "'Add a video' page) and it becomes searchable as soon as it has been processed.")
        from app_pages import add_video
        add_video.file_panel(team)
        return

    st.write("Type a question. The system finds the moments where the answer is, writes a short answer that cites them, "
             "and lets you play each moment.")

    mine_only = not S.get("include_samples")
    scopes = {"All my videos" if mine_only else "All videos": None}
    scopes.update({core.scope_label(v["title"], v["minutes"]): v["video_id"] for v in vids})
    if "pending_scope" in st.session_state:          # a video was just added: select it
        wanted = st.session_state.pop("pending_scope")
        for label, vid in scopes.items():
            if vid == wanted:
                st.session_state["ask_scope"] = label
    if st.session_state.get("ask_scope") not in scopes:
        st.session_state.pop("ask_scope", None)

    c1, c2, c3 = st.columns([3, 2, 2])
    scope = c1.selectbox("Search in", list(scopes), key="ask_scope")
    mode = c2.radio("Method", ["RAG", "Agent (bonus)"], horizontal=True, key="ask_mode",
                    help="RAG: one search, one answer. Agent: plans, may search several times, checks its own answer.")
    visual = c3.radio("Use pictures", ["Auto", "Always", "Never"], horizontal=True, key="ask_visual",
                      disabled=not team.visuals_on,
                      help="Questions about what is SHOWN on screen also search the key frames (CLIP). Auto decides by the wording.")
    video_id = scopes[scope]

    # example questions only exist for the team's own videos
    active = {v["video_id"] for v in vids}
    examples = [q for q in team.questions if q["video_id"] in active and video_id in (None, q["video_id"])]
    if examples:
        options = ["(write your own)"] + [q["question"] for q in examples]
        pick = st.selectbox("Example questions from the team's evaluation sets", options, key="ask_example")
        default_q = "" if pick == options[0] else pick
        qkey = f"ask_q_{options.index(pick)}_{scope}"
    else:
        default_q, qkey = "", f"ask_q_own_{scope}"
    question = st.text_input("Your question", value=default_q, key=qkey)

    if st.button("Ask", type="primary", disabled=not question.strip()):
        try:
            answerer, llm, nli, notes = core.get_answerer(team, S)
            for n in notes:
                st.warning(n)
            use_visual = {"Auto": "auto", "Always": True, "Never": False}[visual]
            with st.spinner("Searching and writing the answer ..."):
                if mode == "RAG":
                    ans = answerer.ask(question.strip(), video_id=video_id, use_visual=use_visual)
                else:
                    ans = core.make_agent(team, answerer, S).run(question.strip(), video_id=video_id)
            ans["engine_is_real"] = answerer.engine_is_real
            st.session_state["last_answer"] = ans
            st.session_state.pop("player", None)
        except Exception as e:
            st.error("Something went wrong while answering.")
            st.exception(e)

    ans = st.session_state.get("last_answer")
    if ans:
        st.markdown("---")
        st.subheader(ans["question"])
        if not ans.get("engine_is_real"):
            st.caption("Answer engine: extractive demo (it picks sentences from the evidence). "
                       "Choose the real model in the sidebar for written answers.")
        core.show_answer_card(team, ans, prefix="ask")
        core.player_panel()

    st.markdown("---")
    with st.expander("Add another video"):
        from app_pages import add_video
        add_video.file_panel(team)