"""Part A: data and embeddings. Shows what Person A produced (read from Person A's saved files)."""
import json

import pandas as pd
import streamlit as st

import app_core as core

D = core.A_DATA


def _csv(name):
    p = D / name
    return pd.read_csv(p) if p.exists() else None


def _img(name, caption):
    p = D / "figures" / name
    if p.exists():
        st.image(str(p), caption=caption)


def _table(df):
    if df is None:
        st.caption("(file not found)")
    else:
        st.dataframe(df, hide_index=True)


def render(team, S):
    st.title("Part A: Data and embeddings")
    st.write("Person A turns videos and podcasts into searchable pieces: transcription with Whisper, cleaning, chunking, "
             "text representations, and the comparison that selected the chunking and embedding model used by the whole system.")
    if not core.a_data_available():
        st.error("Person A's data folder was not found.")
        return
    cfg = json.loads((D / "config.json").read_text(encoding="utf-8"))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected chunking", f"{cfg['chunking']['name']} ({cfg['chunking']['window']} s)")
    c2.metric("Selected embedding", cfg["embedding"]["key"])
    c3.metric("Dev Recall@5", f"{cfg['selection']['dev_metrics']['R@5']:.2f}", help=f"{cfg['selection']['n_dev_questions']} dev questions")
    tm = cfg.get("test_metrics", {})
    c4.metric("Test Recall@5", f"{tm.get('R@5', 0):.2f}", help=f"{tm.get('n_questions', 0)} test questions (used once)")

    t1, t2, t3, t4, t5 = st.tabs(["Dataset", "Cleaning and chunking", "Text representations",
                                  "Chunking and model comparison", "Pictures (key frames)"])

    with t1:
        st.markdown("**Videos** (transcribed with Whisper on the team's computers)")
        _table(_csv("videos.csv"))
        sp = json.loads((D / "split.json").read_text(encoding="utf-8"))
        st.markdown(f"**Split** (seed {sp['seed']}): development videos choose settings, test videos are used once at the end.")
        st.json(sp, expanded=False)
        st.markdown("**Evaluation questions** (Person A's, plus Person C's extra off-topic, picture and multi-part questions)")
        q = pd.DataFrame([{"id": x["qid"], "set": x["split"], "type": x["qtype"], "from": x["source"],
                           "question": x["question"], "answer ranges (s)": ", ".join(f"{a:.0f}-{b:.0f}" for a, b in x["ranges"])}
                          for x in team.questions])
        st.dataframe(q, hide_index=True)
        _img("chunks_per_video_and_split.png", "Chunks per video and split")

    with t2:
        st.markdown("""
**Cleaning.** Tags such as [Music] are removed, text is normalised, and broken caption lines are merged into sentences.
Every chunk keeps **two text versions**: `text` (lightly cleaned, used by the embedding model, the reranker and the language
model) and `text_norm` (lower case, tokens, stopwords removed, used by BM25 and TF-IDF).

**Chunking.** Fixed windows of 20, 40 and 60 seconds with a small overlap, and *semantic* chunks that are cut where the topic
changes (neighbouring windows stop being similar). Every spoken sentence ends up in at least one chunk (checked by code).
""")
        _table(_csv("chunk_stats.csv"))
        a, b = st.columns(2)
        with a:
            _img("chunk_length_histogram.png", "Chunk length")
        with b:
            _img("chunk_length_fixed40_vs_semantic.png", "Fixed 40 s versus semantic chunks")
        _img("semantic_boundaries_example.png", "Where semantic chunking cuts")

    with t3:
        st.markdown("Three ways to represent the same chunks: **TF-IDF** and **BM25** (sparse, exact words) and **dense sentence "
                    "embeddings** (meaning). Compared on the development questions.")
        _table(_csv("a3_recall_table.csv"))
        a, b = st.columns(2)
        with a:
            _img("a3_representation_comparison.png", "Retrieval by representation")
        with b:
            _img("tsne_fixed40_minilm.png", "t-SNE of the chunk embeddings")

    with t4:
        st.markdown("Every combination of chunking (fixed 20, 40, 60 seconds, semantic) and embedding model (MiniLM, BGE, E5) "
                    "on the development questions. The winner was chosen on development data only and evaluated once on the test video.")
        grid = _csv("results_dev_grid.csv")
        if grid is not None:
            st.dataframe(grid.round(3), hide_index=True)
        _img("chunking_model_comparison.png", "Chunking by model")
        st.markdown("**Selected configuration** (`data/config.json`)")
        st.json(cfg, expanded=False)
        ana = D / "analysis.md"
        if ana.exists():
            st.markdown("**Written analysis**")
            st.markdown(ana.read_text(encoding="utf-8"))

    with t5:
        if not team.visuals_on:
            st.info("Picture search is off in this session.")
        else:
            n = team.ns["frame_collection"].count()
            st.markdown(f"One frame every 2 seconds is embedded with **CLIP (clip-ViT-B-32)**; a frame is kept as a key frame only "
                        f"when it is less than 90% similar to the last kept frame, and each key frame gets a short description "
                        f"from **BLIP**. All key frames live in a **ChromaDB** collection: **{n} key frames** right now.")
            T = team.ns["get_frame_table"]()
            titles = {v["video_id"]: v["title"] for v in core.list_videos(team)}
            counts = pd.Series(T["vid"]).value_counts()
            st.dataframe(pd.DataFrame({"video": [titles.get(i, i) for i in counts.index], "key frames": counts.values}), hide_index=True)
