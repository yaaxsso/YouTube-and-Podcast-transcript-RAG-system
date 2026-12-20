"""
Load Person A's and Person B's retrieval code *unchanged* so Person C can run on top of it.

Why this file exists
--------------------
The team's code lives in notebook cells, not in Python modules. In the final merged notebook all
cells run in one kernel, so Person C's cells simply see B's ``searcher`` object. For a standalone
Person C notebook (and for testing) this loader does the same thing: it reads the teammates'
notebooks, executes the cells that *define* things (functions, classes, settings), and skips the
cells that *do* things (upload files, re-transcribe, rebuild chunks, re-index frames, run the
ablation). No teammate file is modified and no code is copied.

Which data is used
------------------
Person A's real dataset on branch ``zee's-part`` (folder ``ragfinal_nemowahwahwah/``): 3 videos,
``split.json``, ``eval_questions.csv``, chunks, the chosen configuration (``config.json``) and the
ChromaDB frame index. Person B's notebook says its Part B cells are meant to run on A's data with the
chunking A selected, so ``CHUNKING`` is taken from A's ``config.json`` (fixed20) instead of B's trial
value (fixed40).

Files this loader WRITES go to ``video_rag/person_c_outputs/cache`` only (embedding cache, a copy of
the ChromaDB folder, clips). A's data folder is only read.
"""
from __future__ import annotations

import ast
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
A_DIR = REPO_ROOT / "ragfinal_nemowahwahwah"                       # Person A's folder (data/ inside)
B_NOTEBOOK = REPO_ROOT / "video_rag" / "Video_RAG_Person_B_with_Visuals.ipynb"
A_NOTEBOOK = A_DIR / "quackquackpersonA.ipynb"
C_DIR = REPO_ROOT / "video_rag"
C_OUT = C_DIR / "person_c_outputs"
# cache folder; PERSON_C_CACHE can move it to a short path (Windows has a 260-character path limit)
C_CACHE = Path(os.environ.get("PERSON_C_CACHE", C_OUT / "cache"))
EXTRA_QUESTIONS = C_DIR / "person_c_questions.csv"

# (text that identifies the cell, mode). "all" runs the whole cell; "defs" keeps only imports,
# function/class definitions and constant assignments (no calls), dropping the cell's actions.
B_CELLS_TEXT = [
    ("SEED = 42", "all"),                              # 1. Setup: imports, folders, constants
    ("def find_media_files", "defs"),                  # 2. (upload part skipped)
    ("class IngestError", "defs"),                     # 3. Whisper helpers (no transcription is run)
    ("def clean_caption_text", "all"),                 # 4. cleaning
    ("def merge_broken_lines", "all"),
    ("def chunk_time_windows", "all"),                 # 4. chunking helpers + load_chunks
    ("MODEL_SPECS = {", "all"),                        # 5. embeddings
    ("class TfidfRetriever", "all"),                   # 5. TF-IDF, BM25, dense, is_hit, metrics
    ("def embed_with_cache", "all"),
    ("def parse_time(", "defs"),                       # 6. parse_ranges (questions come from A's CSV)
    ("RRF_K = 60", "all"),                             # B0 settings
    ("def rrf_fuse(", "all"),                          # B1 hybrid search
    ("class SearchData", "all"),
    ("class Reranker", "all"),                         # B2 rerank
    ("def merge_into_moments", "all"),                 # B3 moments
    ("class MomentSearcher", "all"),
    ("def choose_no_match_threshold", "defs"),
    ("def ndcg_at_k", "all"),                          # B4 metrics
    ("ABLATION = [", "all"),                           # B4 run_ablation (only defined, run on demand)
]
B_CELLS_VISUAL = [
    ("USE_VISUALS = True", "all"),                     # 5b visual settings (cv2, chromadb)
    ("def has_video_stream", "all"),
    ("image_model = SentenceTransformer", "all"),      # loads CLIP + opens ChromaDB
    ("def select_key_frames", "all"),
    ("def attach_visuals_to_chunks", "all"),
    ("def search_frames(", "all"),
    ("def get_frame_table", "all"),                    # B3b visual evidence
    ("class VisualMomentSearcher", "all"),
    ("_system_scores_text = system_scores", "all"),   # B4.0 adds the visual rows to the ablation
]
A_CELLS = [("def transcript_text_at", "defs")]         # A: transcript_text_at, video_link, ...


def _cells(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    return [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]


def _find(cells, marker, path):
    hits = [c for c in cells if marker in c]
    if len(hits) != 1:
        raise RuntimeError(f"expected exactly one cell containing {marker!r} in {Path(path).name}, "
                           f"found {len(hits)}. Did the notebook change?")
    return hits[0]


def _is_literal(node):
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return False


def _defs_only(src):
    keep = []
    for node in ast.parse(src).body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            keep.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and _is_literal(node.value):
            keep.append(node)                       # constants like MY_QUESTIONS = [] ; actions are dropped
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))


def _run(ns, src, mode, label):
    code = src if mode == "all" else _defs_only(src)
    # notebook-only syntax (!pip, %magic) never appears in the selected cells; guard anyway
    code = "\n".join(l for l in code.splitlines() if not l.lstrip().startswith(("!", "%")))
    exec(compile(code, f"<{label}>", "exec"), ns)


def load_team_pipeline(use_visuals: bool = True, choose_threshold: bool = True, verbose: bool = True):
    """Returns a SimpleNamespace with:
    ns (all of A's and B's names), data (B's SearchData), searcher (MomentSearcher with rerank and the
    no-match threshold), searcher_plain (hybrid without rerank), vsearcher (VisualMomentSearcher or None),
    threshold, questions (A's eval set + Person C's extra questions), split, config_a."""
    say = print if verbose else (lambda *a, **k: None)
    C_CACHE.mkdir(parents=True, exist_ok=True)
    os.chdir(A_DIR)                                   # B's code uses relative paths: data/...
    ns = {"__name__": "team_pipeline_ns"}
    b_cells, a_cells = _cells(B_NOTEBOOK), _cells(A_NOTEBOOK)

    cells = list(B_CELLS_TEXT)
    if use_visuals:
        cells = cells[:9] + B_CELLS_VISUAL[:6] + cells[9:] + B_CELLS_VISUAL[6:]
    for marker, mode in cells:
        _run(ns, _find(b_cells, marker, B_NOTEBOOK), mode, f"PersonB:{marker}")
        if marker == "SEED = 42":                    # caches -> Person C's folder, not A's data
            ns["EMB_DIR"] = C_CACHE / "embeddings"
            ns["FIG_DIR"] = C_OUT / "figures"
            for d in (ns["EMB_DIR"], ns["FIG_DIR"]):
                d.mkdir(parents=True, exist_ok=True)
        if marker == "USE_VISUALS = True":          # open a COPY of A's ChromaDB (opening may write to it)
            src, dst = A_DIR / "data" / "chroma", C_CACHE / "chroma"
            if not dst.exists():
                long = (lambda p: "\\\\?\\" + str(p.resolve())) if os.name == "nt" else str
                shutil.copytree(long(src), long(dst))
            ns["CHROMA_DIR"] = dst
        if marker == "RRF_K = 60":
            ns["CLIP_DIR"] = C_CACHE / "clips"
            ns["CLIP_DIR"].mkdir(parents=True, exist_ok=True)
            empty = A_DIR / "data" / "clips"          # B's cell creates this folder; remove it if empty
            if empty.exists() and not any(empty.iterdir()):
                empty.rmdir()
    for marker, mode in A_CELLS:
        _run(ns, _find(a_cells, marker, A_NOTEBOOK), mode, f"PersonA:{marker}")

    import pandas as pd
    config_a = json.loads((A_DIR / "data" / "config.json").read_text(encoding="utf-8"))
    ns["CHUNKING"] = ns["BASE_CHUNKING"] = config_a["chunking"]["name"]
    ns["MODEL_KEY"] = config_a["embedding"]["key"]
    ns["videos_df"] = pd.read_csv(A_DIR / "data" / "videos.csv")
    split = json.loads((A_DIR / "data" / "split.json").read_text(encoding="utf-8"))
    ns["load_split"] = lambda: {"dev": list(split["dev"]), "test": list(split["test"])}
    questions = load_questions(ns)
    ns["QUESTIONS"] = questions                       # B's get_questions() reads this
    say(f"Person A config: chunking={ns['CHUNKING']}, embedding={ns['MODEL_KEY']} | "
        f"videos: {len(ns['videos_df'])} | questions: {len(questions)}")

    data = ns["get_data"](ns["CHUNKING"])
    say(f"Person B SearchData: {len(data.chunks)} chunks, dense matrix {data.E.shape}, "
        f"FAISS: {'yes' if data.faiss_index is not None else 'no'}")
    searcher = ns["MomentSearcher"](data, use_rerank=True)
    searcher_plain = ns["MomentSearcher"](data, use_rerank=False)
    threshold = None
    if choose_threshold:
        dev_all = [q for q in questions if q["video_id"] in split["dev"]]
        threshold, _, _ = ns["choose_no_match_threshold"](searcher, dev_all, split["dev"])
        searcher.no_match_threshold = threshold
    vsearcher = None
    if use_visuals and ns["frame_collection"].count() > 0:
        vsearcher = ns["VisualMomentSearcher"](data, use_rerank=True, no_match_threshold=threshold)
        say(f"visual search on: {ns['frame_collection'].count()} key frames in ChromaDB")
    return SimpleNamespace(ns=ns, data=data, searcher=searcher, searcher_plain=searcher_plain,
                           vsearcher=vsearcher, threshold=threshold, questions=questions, split=split,
                           config_a=config_a)


def load_questions(ns):
    """Person A's data/eval_questions.csv plus Person C's person_c_questions.csv (off-topic, visual and
    multi-part questions written by Person C for the answer evaluation). Same fields as B expects."""
    import pandas as pd
    frames = [pd.read_csv(A_DIR / "data" / "eval_questions.csv", dtype=str, keep_default_na=False)
                .assign(source="person_A")]
    if EXTRA_QUESTIONS.exists():
        frames.append(pd.read_csv(EXTRA_QUESTIONS, dtype=str, keep_default_na=False).assign(source="person_C"))
    out = []
    for df in frames:
        for r in df.to_dict("records"):
            ranges = [] if r["qtype"] == "off-topic" else ns["parse_ranges"](r["answer_ranges"])
            out.append({"qid": r["qid"], "split": r["split"], "video_id": r["video_id"],
                        "question": r["question"].strip(), "qtype": r["qtype"], "ranges": ranges,
                        "reference_answer": r.get("reference_answer", ""), "source": r["source"]})
    return out
