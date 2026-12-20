"""Part B: retrieval lab. Runs Person B's functions on a question and shows every stage side by side."""
import numpy as np
import pandas as pd
import streamlit as st

import app_core as core

fmt = core.fmt


def _rows(team, S_row, n, question_info=None, offset=0.0):
    data, ns = team.data, team.ns
    order = [i for i in np.argsort(-S_row) if np.isfinite(S_row[i])][:n]
    rows = []
    for rank, i in enumerate(order, 1):
        c = data.chunks[i]
        row = {"rank": rank, "video": core.video_title(team, c["video_id"]), "from": fmt(c["start"]), "to": fmt(c["end"]),
               "score": round(float(S_row[i]) - offset, 3), "text": c["text"][:140] + ("..." if len(c["text"]) > 140 else "")}
        if question_info is not None:
            row["right place?"] = "yes" if ns["is_hit"](c, question_info) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def render(team, S):
    st.title("Part B: Retrieval lab")
    st.write("Person B finds the best moments for a question: exact words (BM25), meaning (dense vectors in FAISS), "
             "both combined (Reciprocal Rank Fusion), re-read by a cross-encoder, and merged into moments.")
    tab_lab, tab_eval, tab_set = st.tabs(["Try a search", "Retrieval metrics (ablation)", "Settings and threshold"])
    with tab_lab:
        lab(team)
    with tab_eval:
        evaluation(team)
    with tab_set:
        settings(team)


def lab(team):
    ns, data = team.ns, team.data
    vids = core.list_videos(team)
    scopes = {"All videos": None}
    scopes.update({v["title"]: v["video_id"] for v in vids})
    scope = st.selectbox("Search in", list(scopes), key="b_scope")
    video_id = scopes[scope]
    ex = [q for q in team.questions if q["qtype"] != "off-topic" and video_id in (None, q["video_id"])]
    options = ["(write your own)"] + [f"{q['question']}  [{q['qid']}]" for q in ex]
    pick = st.selectbox("Example question with a known answer (the hit column will show where the right place is)",
                        options, key="b_example")
    known = None if pick == options[0] else ex[options.index(pick) - 1]
    question = st.text_input("Question", value=known["question"] if known else "", key=f"b_q_{options.index(pick)}_{scope}")
    if st.button("Search", type="primary", disabled=not question.strip(), key="b_go"):
        with st.spinner("Running every stage ..."):
            q = [question.strip()]
            pool = data.pool(video_id)
            S_tfidf = ns["restrict"](np.asarray(data.tfidf.scores_many(q), dtype=float), pool)
            S_bm25 = ns["restrict"](np.asarray(data.bm25.scores_many(q), dtype=float), pool)
            S_dense = ns["restrict"](np.asarray(data.dense_scores_many(q), dtype=float), pool)
            fused = ns["rrf_fuse"]([data.dense_scores_many(q), data.bm25.scores_many(q)], pool)
            reranked, best = ns["rerank_scores"](fused, data.chunks, q)
            moments = team.searcher.find_moments(q[0], video_id=video_id)
            vmoments = team.vsearcher.find_moments(q[0], video_id=video_id) if team.vsearcher else None
        st.session_state["b_result"] = dict(question=q[0], known=known, tfidf=S_tfidf, bm25=S_bm25, dense=S_dense,
                                            fused=np.asarray(fused)[0], reranked=np.asarray(reranked)[0],
                                            moments=moments, vmoments=vmoments)

    r = st.session_state.get("b_result")
    if not r:
        return
    info = r["known"]
    st.markdown(f"**Question:** {r['question']}")
    if info:
        st.caption("Correct answer range: " + ", ".join(f"{fmt(a)} to {fmt(b)}" for a, b in info["ranges"]))
    names = [("TF-IDF", r["tfidf"][0], 0.0), ("BM25 (exact words)", r["bm25"][0], 0.0), ("Dense (meaning)", r["dense"][0], 0.0),
             ("Hybrid (RRF)", r["fused"], 0.0), ("Hybrid + cross-encoder", r["reranked"], 1e6)]
    tabs = st.tabs([n for n, _, _ in names])
    for tab, (n, row, off) in zip(tabs, names):
        with tab:
            st.dataframe(_rows(team, row, 5, info, off), hide_index=True)
    st.caption("Scores are not comparable between tabs: TF-IDF and BM25 use word statistics, dense uses cosine similarity, "
               "hybrid uses rank fusion (1/(60+rank)), and the cross-encoder score is a raw model score.")

    st.subheader("Final moments (what Person C receives)")
    st.caption("Top chunks of the last stage are merged when they are close in time. The confidence comes from the cross-encoder; "
               "below the threshold the moment is flagged as 'no good match'.")
    ms = r["vmoments"] or r["moments"]
    for i, m in enumerate(ms, 1):
        conf = f"{m['confidence']:.2f}" if m.get("confidence") is not None else "n/a"
        flag = "  | **no good match**" if m["no_match"] else ""
        hit = "  | **right place**" if info and team.ns["is_hit"](m, info) else ""
        st.markdown(f"**{i}. {m['title']}, {fmt(m['start'])} to {fmt(m['end'])}**  | confidence {conf}{flag}{hit}")
        st.write(m["text"][:500] + ("..." if len(m["text"]) > 500 else ""))
        core.show_frames(m.get("frames", []), m["video_id"])
        if st.button("▶ Play", key=f"b_play_{i}"):
            core.request_play(m["video_id"], m["start"], m["end"], f"{m['title']}, {fmt(m['start'])}")
    core.player_panel()


def evaluation(team):
    st.write("The same questions go through every system, adding one idea at a time. Development questions are used to make "
             "choices; the test questions are used once for the final numbers.")
    split = st.radio("Questions", ["dev", "test"], horizontal=True, key="b_split")
    out = core.OUTPUTS / f"retrieval_ablation_{split}.csv"
    if st.button(f"Run the retrieval evaluation on the {split} questions", key="b_run_eval"):
        with st.spinner("Evaluating every retrieval system (the reranker and CLIP make this take a minute) ..."):
            try:
                table, _, qs = team.ns["run_ablation"](split)
                core.OUTPUTS.mkdir(parents=True, exist_ok=True)
                table.to_csv(out, index=False)
                st.session_state[f"b_eval_{split}"] = (table, len(qs))
            except Exception as e:
                st.error("The evaluation failed.")
                st.exception(e)
    saved = st.session_state.get(f"b_eval_{split}")
    if saved:
        table, n = saved
    elif out.exists():
        table, n = pd.read_csv(out), None
        st.caption("Showing the last saved run.")
    else:
        st.info("Nothing to show yet. Press the button.")
        return
    show = table.drop(columns=[c for c in ["chunking", "n_questions"] if c in table.columns])
    st.dataframe(show.round(3), hide_index=True)
    n_q = n or (int(table["n_questions"].iloc[0]) if "n_questions" in table.columns else None)
    if n_q:
        st.caption(f"{n_q} answerable {split} questions. One question is worth {1 / n_q:.2f} of Recall, so small differences are not reliable.")
    cols = [c for c in ["R@5", "MRR@10", "nDCG@5", "TimeHit@3"] if c in show.columns]
    if cols and "system" in show.columns:
        st.bar_chart(show.set_index("system")[cols])
    st.markdown("**Metrics.** Recall@k: share of questions with a right chunk in the top k. MRR@10: 1 / rank of the first right chunk. "
                "nDCG@5: rewards right chunks that come early. TimeHit@3: one of the top 3 merged *moments* overlaps the right range.")


def settings(team):
    ns = team.ns
    cfg = {"RRF constant": ns["RRF_K"], "Chunks read by the reranker": ns["N_CANDIDATES"],
           "Chunks merged into moments": ns["N_MERGE"], "Merge gap (s)": ns["MERGE_GAP_SEC"],
           "Longest moment (s)": ns["MAX_MOMENT_SEC"], "Moments returned": ns["TOP_MOMENTS"],
           "Reranker": ns["RERANKER_NAME"], "Chunking": ns["CHUNKING"], "Embedding model": ns["MODEL_KEY"],
           "No-match threshold": None if team.threshold is None else round(team.threshold, 3)}
    st.dataframe(pd.DataFrame({"setting": list(cfg), "value": [str(v) for v in cfg.values()]}), hide_index=True)
    st.markdown("**No good match.** Some questions are not answered in the video. The cross-encoder's best score is low for those, "
                "so Person B picks the threshold that separates answerable from off-topic *development* questions best. "
                "Below it, Person C answers 'not found' without calling the language model.")
    if st.button("Show how the threshold was chosen", key="b_thr"):
        dev_all = [q for q in team.questions if q["video_id"] in team.split["dev"]]
        thr, pos, neg = ns["choose_no_match_threshold"](team.searcher, dev_all, team.split["dev"])
        if pos and neg:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.hist(pos, bins=10, alpha=0.7, label="answerable")
            ax.hist(neg, bins=10, alpha=0.7, label="off-topic")
            if thr is not None:
                ax.axvline(thr, color="k", linestyle="--", label="threshold")
            ax.set_xlabel("best cross-encoder score"); ax.set_ylabel("questions"); ax.legend()
            st.pyplot(fig)
