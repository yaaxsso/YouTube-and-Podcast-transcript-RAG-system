# Video RAG website (Streamlit)

One site for all three parts.

    pip install -r video_rag/requirements-app.txt      # also needs ffmpeg on the computer
    streamlit run video_rag/app.py                      # run from the repository root, on branch Gomana's-part

| Page | What it shows | Part |
|---|---|---|
| Ask | question -> moments -> cited answer (RAG or agent) -> player | A + B + C |
| Explore a video | transcript, search inside it, chunks, key frames, play any moment | A |
| Add a video | upload a file or a YouTube link; it becomes searchable at once | A + B |
| Part A | dataset, cleaning, chunking, TF-IDF/BM25/dense, model grid, key frames | A |
| Part B | every retrieval stage side by side, ablation table, settings, no-match threshold | B |
| Part C | prompts, grounding check, error handling, agent, answer metrics, unit tests | C |
| About the project | how the parts connect, completeness check, how to run | all |

Tests (fast, no downloads): `python -m pytest video_rag/tests -q`
(`test_app.py` runs every page with stand-in models from `tests/stubs_models.py`.)
