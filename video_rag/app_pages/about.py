"""About: how the three parts fit together, a completeness check, and how to run everything."""
import pandas as pd
import streamlit as st

import app_core as core

REPO = core.A_ORIGINAL.parent
VR = core.APP_DIR


def _exists(p):
    return "yes" if p.exists() else "MISSING"


def render(team, S):
    st.title("About the project")
    st.write("A question-answering system for videos and podcasts. You ask a question; it finds the moments where the answer is "
             "spoken or shown, writes a short answer that cites them, checks the answer against the evidence, and lets you play "
             "each moment.")

    st.subheader("How the three parts fit together")
    st.graphviz_chart("""
digraph G {
  rankdir=LR; node [shape=box, style=rounded, fontsize=11];
  media [label="videos, podcasts,\\nYouTube links"];
  A [label="Part A\\nWhisper, cleaning, chunking,\\nembeddings, CLIP key frames"];
  B [label="Part B\\nBM25 + dense (RRF), reranker,\\nmoments, no-match threshold,\\nvisual evidence"];
  C [label="Part C\\ncited answer, NLI grounding,\\nagent, answer metrics"];
  U [label="This website\\nplayer at the cited moment"];
  media -> A -> B -> C -> U;
}""")
    st.markdown("""
| Part | What it does | Where it lives | Page |
|---|---|---|---|
| **A** | transcripts, cleaning, chunks, TF-IDF / BM25 / dense representations, chunking and model comparison, CLIP key frames in ChromaDB | `ragfinal_nemowahwahwah/quackquackpersonA.ipynb` and its `data/` | Part A, Add a video, Explore |
| **B** | hybrid search, cross-encoder reranking, moments with timestamps, no-match threshold, visual evidence, retrieval metrics and ablation | `video_rag/Video_RAG_Person_B_with_Visuals.ipynb` | Part B, Ask |
| **C** | prompt, citations, NLI grounding check, error handling, agent, answer metrics, unit tests | `video_rag/person_c.py`, `Video_RAG_Person_C.ipynb`, `tests/` | Part C, Ask |
| **Website** | one place to use all of it | `video_rag/app.py`, `app_core.py`, `app_pages/` | all |

The website does not copy or rewrite the team's code. `team_pipeline.py` runs the notebook cells that *define* things, and
the pages call those functions. Files the app writes go to `video_rag/app_workspace`; the teammates' data is only read.
""")

    st.subheader("Completeness check")
    st.caption("Looks for every piece of the project on this computer.")
    a = core.A_DATA
    checks = [
        ("Part A", "notebook", REPO / "ragfinal_nemowahwahwah" / "quackquackpersonA.ipynb"),
        ("Part A", "chunks (fixed20)", a / "chunks" / "fixed20.json"),
        ("Part A", "transcripts", a / "transcripts"),
        ("Part A", "embeddings", a / "embeddings"),
        ("Part A", "selected configuration", a / "config.json"),
        ("Part A", "dev / test split", a / "split.json"),
        ("Part A", "evaluation questions", a / "eval_questions.csv"),
        ("Part A", "result tables (grid, representations)", a / "results_dev_grid.csv"),
        ("Part A", "key frames", a / "frames"),
        ("Part A", "ChromaDB frame index", a / "chroma"),
        ("Part A", "media files (for the player)", a / "media"),
        ("Part A", "figures", a / "figures"),
        ("Part B", "notebook", VR / "Video_RAG_Person_B_with_Visuals.ipynb"),
        ("Part C", "answers module", VR / "person_c.py"),
        ("Part C", "notebook", VR / "Video_RAG_Person_C.ipynb"),
        ("Part C", "extra questions (off-topic, visual, multi-part)", VR / "person_c_questions.csv"),
        ("Part C", "unit tests", VR / "tests" / "test_person_c.py"),
        ("Part C", "integration test", VR / "tests" / "test_integration_team.py"),
        ("Glue", "team loader", VR / "team_pipeline.py"),
        ("Website", "entry point", VR / "app.py"),
        ("Website", "shared code", VR / "app_core.py"),
        ("Website", "pages", VR / "app_pages" / "part_c.py"),
        ("Website", "requirements", VR / "requirements-app.txt"),
    ]
    df = pd.DataFrame([{"part": p, "item": i, "found": _exists(f)} for p, i, f in checks])
    missing = int((df["found"] == "MISSING").sum())
    (st.success if missing == 0 else st.warning)(
        "Everything was found." if missing == 0 else f"{missing} item(s) not found. See the table.")
    st.dataframe(df, hide_index=True)

    st.subheader("What is running right now")
    cfg = core.make_config(S)
    st.dataframe(pd.DataFrame({"setting": ["Videos", "Chunks", "Chunking / embedding (Person A)", "Picture search (CLIP)",
                                           "No-match threshold (Person B)", "Answer engine (Person C)", "Prompt / temperature",
                                           "Grounding check"],
                               "value": [str(len(core.list_videos(team))), str(len(team.data.chunks)),
                                         f"{team.ns['CHUNKING']} / {team.ns['MODEL_KEY']}", "on" if team.visuals_on else "off",
                                         "-" if team.threshold is None else f"{team.threshold:.2f}",
                                         S["engine"], f"{cfg.prompt_version} / {cfg.temperature}",
                                         "NLI model" if S["use_nli"] else "off"]}), hide_index=True)

    st.subheader("How to run it")
    st.code("""# from the repository root, on the branch that has all three parts (Gomana's-part)
pip install -r video_rag/requirements-app.txt
streamlit run video_rag/app.py""", language="bash")
    st.markdown("`ffmpeg` must be installed (Whisper and the player need it). Adding a YouTube video needs `youtube-transcript-api` "
                "(captions) and optionally `yt-dlp` (audio). The first start downloads the embedding, reranker and CLIP models; "
                "the real language model (about 3 GB) downloads the first time you choose it in the sidebar.")
