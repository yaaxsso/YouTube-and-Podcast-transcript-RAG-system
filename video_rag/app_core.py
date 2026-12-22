"""Shared code for the Streamlit app.

The app does not re-implement anything of the team's work:

* Person A (data and embeddings) and Person B (retrieval) live in notebooks. ``team_pipeline.py``
  (written for Person C) executes the notebook cells that DEFINE things and gives back one object
  with the searchers. The app uses exactly that object.
* Person C (answers, citations, grounding check, agent, answer metrics) is ``person_c.py``.

Written files never touch the teammates' data: the app works on a COPY of Person A's light data
(transcripts, chunks, captions, ChromaDB) in ``video_rag/app_workspace``. Media files and key frames
are only read from Person A's folder. Videos you add in the app are saved in the workspace.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import person_c as pc          # noqa: E402  (Person C)
import team_pipeline as tp     # noqa: E402  (loads Person A and Person B)

A_ORIGINAL = tp.REPO_ROOT / "ragfinal_nemowahwahwah"          # Person A's folder (read only)
A_DATA = A_ORIGINAL / "data"
# a short path helps on Windows (260 character limit): set RAG_APP_WORKSPACE=C:\ragws
WORKSPACE = Path(os.environ.get("RAG_APP_WORKSPACE", APP_DIR / "app_workspace")).resolve()
WS_DATA = WORKSPACE / "data"
OUTPUTS = WORKSPACE / "outputs"

LIGHT_DIRS = ["transcripts", "chunks", "captions", "chroma"]
LIGHT_FILES = ["config.json", "split.json", "videos.csv", "eval_questions.csv"]
WEB_VIDEO = {".mp4", ".webm", ".ogv"}
WEB_AUDIO = {".mp3", ".wav", ".ogg", ".m4a", ".flac"}
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".aac", ".ogg", ".opus", ".flac", ".wma"}

ENGINE_REAL = "Qwen2.5-1.5B (real language model, slow on a CPU)"
ENGINE_DEMO = "Extractive demo (instant, no language model)"

fmt = pc.format_timestamp


# =============================================================================================
# Loading Person A + Person B
# =============================================================================================
def a_data_available() -> bool:
    return (A_DATA / "config.json").exists() and (A_DATA / "chunks").exists()


def ensure_workspace():
    """Copy Person A's light data once. Person A's folder itself is never written."""
    if (WS_DATA / "config.json").exists():
        return
    if not a_data_available():
        raise FileNotFoundError(
            f"Person A's data folder was not found at {A_DATA}. Use the branch that contains the folder "
            "'ragfinal_nemowahwahwah' (Gomana's-part has everything).")
    WS_DATA.mkdir(parents=True, exist_ok=True)
    for name in LIGHT_DIRS:
        if (A_DATA / name).exists():
            shutil.copytree(A_DATA / name, WS_DATA / name, dirs_exist_ok=True)
    for name in LIGHT_FILES:
        if (A_DATA / name).exists():
            shutil.copy(A_DATA / name, WS_DATA / name)
    for name in ["media", "frames"]:
        (WS_DATA / name).mkdir(exist_ok=True)


# =============================================================================================
# Which videos does the app work on? Your own, unless you switch the team's samples on.
# =============================================================================================
_SCOPE = {"restrict": False, "include_samples": False}


def set_scope(restrict: bool, include_samples: bool):
    """Called by app.py on every run. restrict=True (Ask page): a search over 'all videos' only looks at the videos
    the user added, not at the team's sample videos, unless include_samples is on."""
    _SCOPE["restrict"], _SCOPE["include_samples"] = bool(restrict), bool(include_samples)


def sample_video_ids(team=None) -> set:
    """The team's own videos (the dev and test sets of Person A)."""
    if team is not None:
        return set(team.split["dev"]) | set(team.split["test"])
    for f in (WS_DATA / "split.json", A_DATA / "split.json"):
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            return set(d.get("dev", [])) | set(d.get("test", []))
    return set()


def count_user_videos() -> int:
    """How many videos the user added (cheap: reads file names only, works before the pipeline is loaded)."""
    tdir = ws_dir("transcripts")
    if not tdir.exists():
        return 0
    return len({f.stem for f in tdir.glob("*.json")} - sample_video_ids())


def active_video_ids(team):
    """Video ids searches work on, or None for 'everything' (samples switched on)."""
    if _SCOPE["include_samples"]:
        return None
    tdir = ws_dir("transcripts")
    mine = {f.stem for f in tdir.glob("*.json")} - sample_video_ids(team) if tdir.exists() else set()
    return sorted(mine)


def install_scope(team):
    """Make 'search all videos' mean 'search the active videos'. Person B's search code asks SearchData.pool(None)
    for 'all videos'; we answer with the active ones. Explicit video ids (a chosen video) are never changed."""
    data = team.data
    if getattr(data, "_app_scoped", False):
        return
    original = data.pool

    def pool(video_ids=None):
        if video_ids is None and _SCOPE["restrict"]:
            ids = active_video_ids(team)
            if ids is not None:
                return original(ids)
        return original(video_ids)

    data.pool = pool
    data._app_scoped = True


def scope_label(title: str, minutes) -> str:
    return f"{title} ({minutes} min)"


def notify_added(result: dict):
    """Remember the video that was just added so the next page can select it and say it worked."""
    st.session_state["add_notice"] = result
    st.session_state["pending_scope"] = result["video_id"]


def pop_add_notice():
    return st.session_state.pop("add_notice", None)


def go_to(page: str):
    """Button callback: switch the page in the sidebar."""
    st.session_state["page"] = page


@st.cache_resource(show_spinner="Loading Person A's data and Person B's retrieval (the first start takes a minute)...")
def load_team(use_visuals: bool = True):
    ensure_workspace()
    tp.A_DIR = WORKSPACE                         # the teammates' loader works on the workspace copy
    tp.C_CACHE = WORKSPACE / "cache"
    tp.C_OUT = WORKSPACE / "outputs"
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    try:
        team = tp.load_team_pipeline(use_visuals=use_visuals, verbose=False)
        team.visuals_on = team.vsearcher is not None
        team.visual_error = None
    except Exception as e:                       # for example no CLIP / ChromaDB installed
        if not use_visuals:
            raise
        team = tp.load_team_pipeline(use_visuals=False, verbose=False)
        team.visuals_on = False
        team.visual_error = f"{type(e).__name__}: {e}"
    install_scope(team)
    return team


def enter_workspace():
    """Person B's code uses relative paths (data/...), so it must run with the workspace as the current folder.
    app.py puts the launch folder back at the end of every run (Streamlit needs it to find app.py again)."""
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    os.chdir(WORKSPACE)


def reset_workspace():
    os.chdir(APP_DIR)
    shutil.rmtree(WORKSPACE, ignore_errors=True)
    st.cache_resource.clear()


# =============================================================================================
# Videos, media, frames
# =============================================================================================
def ws_dir(name: str) -> Path:
    return WS_DATA / name


def read_transcript(video_id: str):
    f = ws_dir("transcripts") / f"{video_id}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def list_videos(team, active_only: bool = False):
    """All videos in the workspace. active_only=True: only the ones the app works on now (yours, plus the team's
    samples when they are switched on)."""
    topics = {}
    try:
        import pandas as pd
        v = pd.read_csv(WS_DATA / "videos.csv")
        topics = dict(zip(v["video_id"], v["topic"]))
    except Exception:
        pass
    rows = []
    for f in sorted(ws_dir("transcripts").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        segs = d.get("segments", [])
        minutes = (segs[-1]["start"] + segs[-1]["duration"]) / 60 if segs else 0.0
        vid = d["video_id"]
        src = str(d.get("source", ""))
        rows.append({"video_id": vid, "title": d.get("title", vid), "minutes": round(minutes, 1),
                     "topic": topics.get(vid, ""),
                     "set": "team sample (dev)" if vid in team.split["dev"] else "team sample (test)" if vid in team.split["test"] else "yours",
                     "origin": "YouTube" if src.startswith("http") else "local file"})
    if active_only and not _SCOPE["include_samples"]:
        samples = sample_video_ids(team)
        rows = [r for r in rows if r["video_id"] not in samples]
    return rows


def video_title(team, video_id: str) -> str:
    d = read_transcript(video_id)
    return d.get("title", video_id) if d else video_id


def media_source(video_id: str):
    """Where to play a video from: {'kind': 'url'|'video'|'audio', 'path'|'url'} or None."""
    d = read_transcript(video_id)
    if not d:
        return None
    src = str(d.get("source", ""))
    if src.startswith("http"):
        return {"kind": "url", "url": src}
    name = re.split(r"[\\/]", src)[-1]                    # sources written on Windows contain backslashes
    for folder in (WS_DATA / "media", A_DATA / "media"):
        p = folder / name
        if p.exists():
            return {"kind": "audio" if p.suffix.lower() in AUDIO_EXTS else "video", "path": p}
    return None


def resolve_frame(path_str: str, video_id: str = ""):
    parts = [p for p in re.split(r"[\\/]", str(path_str)) if p]
    if not parts:
        return None
    name = parts[-1]
    vid = parts[-2] if len(parts) >= 2 else video_id
    for base in (WS_DATA / "frames", A_DATA / "frames"):
        p = base / vid / name
        if p.exists():
            return p
    return None


def web_clip(path: Path, start: float, end: float, audio: bool) -> Path | None:
    """Cut a small browser-friendly clip with ffmpeg (for formats a browser cannot play)."""
    out_dir = WORKSPACE / "cache" / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}_{int(start)}_{int(end)}{'.mp3' if audio else '.mp4'}"
    if not out.exists():
        tail = ["-vn", "-acodec", "libmp3lame"] if audio else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-c:a", "aac"]
        cmd = ["ffmpeg", "-y", "-nostdin", "-ss", str(max(0, start)), "-i", str(path), "-t", str(max(1, end - start))] + tail + [str(out)]
        try:
            subprocess.run(cmd, capture_output=True, check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None
    return out


def play(video_id: str, start: float, end: float | None = None, pad: float = 2.0, label: str = ""):
    """Show the player at a moment. Original files play from the start second; YouTube opens the player at that second."""
    src = media_source(video_id)
    if src is None:
        st.info("The original media file is not on this computer, so only the text is available.")
        return
    t0 = max(0, int(start - pad))
    t1 = int(end + pad) if end else None
    if label:
        st.caption(label)
    if src["kind"] == "url":
        st.video(src["url"], start_time=t0)
        st.markdown(f"[Open on YouTube at {fmt(start)}]({src['url']}{'&' if '?' in src['url'] else '?'}t={t0})")
    elif src["kind"] == "audio":
        if src["path"].suffix.lower() in WEB_AUDIO:
            st.audio(str(src["path"]), start_time=t0)
        else:
            clip = web_clip(src["path"], t0, t1 or t0 + 60, audio=True)
            st.audio(str(clip)) if clip else st.warning("ffmpeg is needed to play this audio format.")
    else:
        if src["path"].suffix.lower() in WEB_VIDEO:
            kwargs = {"start_time": t0}
            if t1:
                kwargs["end_time"] = t1
            st.video(str(src["path"]), **kwargs)
        else:
            clip = web_clip(src["path"], t0, t1 or t0 + 60, audio=False)
            st.video(str(clip)) if clip else st.warning("ffmpeg is needed to play this video format.")


def request_play(video_id: str, start: float, end: float, label: str = ""):
    st.session_state["player"] = {"video_id": video_id, "start": float(start), "end": float(end), "label": label}


def player_panel(prefix: str = "player"):
    p = st.session_state.get("player")
    if not p:
        return
    st.markdown("---")
    st.subheader("Player")
    play(p["video_id"], p["start"], p["end"], label=p.get("label", ""))


# =============================================================================================
# Person C's engine (language model, grounding check, answerer)
# =============================================================================================
@st.cache_resource(show_spinner="Loading the language model (the first time this downloads about 3 GB)...")
def load_llm(name: str, load_in_4bit: bool):
    return pc.QwenLLM(name, load_in_4bit=load_in_4bit, seed=42)


@st.cache_resource(show_spinner="Loading the grounding (NLI) model...")
def load_nli(name: str):
    return pc.NLIGrounder(name)


# A fuller answer style for the app. Person C's prompts v1 and v2 stay exactly as they are (they answer in 1 to 3 sentences).
pc.PROMPTS.setdefault("explain", (
    "You explain what a video says to a person who is new to the topic. You may only use the numbered evidence below "
    "(transcript excerpts and, if present, short automatic descriptions of what is on screen).\n"
    "Rules:\n"
    "1. Use only facts written in the evidence. Do not add outside knowledge.\n"
    "2. Ignore remarks that are not part of the question, like 'I don't understand'. Just answer the question simply.\n"
    "3. Start with one sentence that answers directly. Then explain in plain words, step by step, in 4 to 6 sentences "
    "in total. Use the examples from the evidence if there are any.\n"
    "4. End every sentence with the number of the evidence that supports it, like [1] or [2].\n"
    "5. Never write times or timestamps.\n"
    f"6. If the evidence does not answer the question, reply exactly: {pc.NOT_FOUND_TEXT}"))

ANSWER_STYLES = {"Short (1 to 3 sentences)": None, "Detailed explanation (slower)": "explain"}


def make_config(settings: dict) -> "pc.CConfig":
    explain = settings["prompt_version"] == "explain"
    return dataclasses.replace(pc.CConfig(), prompt_version=settings["prompt_version"],
                               temperature=settings["temperature"], top_k=settings["top_k"],
                               max_moments=settings["max_moments"],
                               max_new_tokens=350 if explain else pc.CConfig().max_new_tokens)


def get_answerer(team, settings: dict):
    """Returns (answerer, llm, nli, notes). Falls back to the demo engine if the real model cannot load."""
    cfg = make_config(settings)
    notes, llm, real = [], None, False
    if settings["engine"] == ENGINE_REAL:
        try:
            llm, real = load_llm(cfg.llm_name, cfg.load_in_4bit), True
        except Exception as e:
            notes.append(f"The language model could not be loaded ({type(e).__name__}: {e}). Using the extractive demo instead.")
    if llm is None:
        llm = pc.extractive_fake_llm()
    nli = None
    if settings["use_nli"]:
        try:
            nli = load_nli(cfg.nli_name)
        except Exception as e:
            notes.append(f"The grounding model could not be loaded ({type(e).__name__}: {e}). The grounding check is off.")
    answerer = pc.RAGAnswerer(team.searcher, llm, nli, team.vsearcher, cfg, link_fn=team.ns["video_link"])
    answerer.engine_is_real = real
    return answerer, llm, nli, notes


def make_agent(team, answerer, settings: dict):
    agent = pc.VideoAgent(answerer, read_window=team.ns["transcript_text_at"], config=answerer.cfg)
    if settings.get("fast_plan", True):
        # Person C's planner asks the language model to write a JSON plan: on a CPU that alone takes a minute or more.
        # The rule-based router (also Person C's code) splits multi-part questions and spots picture questions instantly.
        agent.plan = lambda question: (agent.rule_plan(question), "rules")
    return agent


# =============================================================================================
# Showing an answer
# =============================================================================================
STATUS_TEXT = {
    "answered": ("success", "Answered from the video"),
    "answered_trimmed": ("success", "Answered (unsupported sentences were removed by the agent)"),
    "partially_grounded": ("warning", "Answered, but some sentences are not fully supported by the evidence"),
    "not_found": ("info", "Not found in the video"),
    "llm_error": ("error", "The language model failed. The relevant moments are listed instead"),
}


def highlight_citations(text: str) -> str:
    return re.sub(r"\[(\d+)\]", r"**[\1]**", text or "")


def show_answer_card(team, ans: dict, prefix: str = "ans"):
    kind, label = STATUS_TEXT.get(ans.get("status"), ("info", str(ans.get("status"))))
    getattr(st, kind)(label)
    st.markdown(highlight_citations(ans.get("answer", "")))
    if ans.get("reason"):
        st.caption(f"Why: {ans['reason']}")
    for w in ans.get("warnings", []):
        st.warning(w)

    sources = ans.get("sources", [])
    if sources:
        st.markdown("**Sources (click to play the moment)**")
        for s in sources:
            auto = " (added by the grounding check)" if s.get("auto") else ""
            c1, c2 = st.columns([4, 1])
            if c1.button(f"▶ [{s['n']}] {s['title']} at {s['label']}{auto}", key=f"{prefix}_play_{s['n']}_{s['video_id']}_{int(s['start'])}"):
                request_play(s["video_id"], s["start"], s["end"], f"{s['title']}, {s['label']}")
            if s.get("link"):
                c2.markdown(f"[YouTube link]({s['link']})")

    g = ans.get("grounding")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grounded", {True: "yes", False: "no", None: "not checked"}[ans.get("grounded")])
    c2.metric("Faithfulness", f"{g['faithfulness']:.2f}" if g and g.get("faithfulness") is not None else "n/a")
    c3.metric("Search", ans.get("search_mode", "-"))
    c4.metric("Time", f"{ans.get('timing', {}).get('answer_s', 0) + ans.get('timing', {}).get('search_s', 0):.1f} s")

    if g and g.get("sentences"):
        with st.expander("Grounding check: is each sentence supported by the evidence? (Person C, NLI model)"):
            import pandas as pd
            st.dataframe(pd.DataFrame([{"sentence": s["sentence"], "cited": s["cited"],
                                        "P(entailment)": None if s["entailment"] is None else round(s["entailment"], 2),
                                        "supported": s["supported"]} for s in g["sentences"]]), hide_index=True)

    moments = ans.get("moments", [])
    if moments:
        with st.expander(f"Evidence passed to the language model ({len(moments)} moments from Person B's search)"):
            for i, m in enumerate(moments, 1):
                conf = f"{m['confidence']:.2f}" if m.get("confidence") is not None else "n/a"
                st.markdown(f"**[{i}] {m.get('title', m['video_id'])}, {fmt(m['start'])} to {fmt(m['end'])}** "
                            f"(confidence {conf}{', below the no-match threshold' if m.get('no_match') else ''})")
                st.write(m.get("text", ""))
                show_frames(m.get("frames", []), m["video_id"])
                if st.button("▶ Play this moment", key=f"{prefix}_ev_{i}_{m['video_id']}_{int(m['start'])}"):
                    request_play(m["video_id"], m["start"], m["end"], f"{m.get('title', '')}, {fmt(m['start'])}")

    if ans.get("trace"):
        show_agent_trace(ans)
    if ans.get("raw_llm") and st.checkbox("Show the raw language model output", key=f"{prefix}_raw"):
        st.code(ans["raw_llm"])


def show_frames(frames, video_id: str = "", max_n: int = 3):
    shown = []
    for f in (frames or [])[:max_n]:
        p = resolve_frame(f.get("frame_path", ""), f.get("video_id", video_id))
        if p:
            shown.append((p, f"{fmt(f['time'])}: {f.get('caption', '')}"[:80]))
    if shown:
        cols = st.columns(len(shown))
        for col, (p, cap) in zip(cols, shown):
            col.image(str(p), caption=cap)


def show_agent_trace(ans: dict):
    import pandas as pd
    plan = ans.get("plan") or {}
    with st.expander("Agent: plan and step-by-step trace (Person C, bonus)", expanded=True):
        st.markdown(f"**Plan** ({ans.get('plan_source')}): type `{plan.get('type')}`, "
                    f"needs pictures: `{plan.get('needs_visual')}`")
        for i, sq in enumerate(plan.get("sub_questions", []), 1):
            st.markdown(f"{i}. {sq}")
        st.dataframe(pd.DataFrame([{"step": s["step"], "kind": s["kind"], "what happened": s["detail"],
                                    "ms": s.get("ms")} for s in ans["trace"]]), hide_index=True)
        st.caption(f"Steps used: {ans.get('steps_used')} (limit {pc.CConfig().agent_max_steps}) | "
                   f"stopped early: {ans.get('stopped_reason') or 'no'}")


# =============================================================================================
# Adding a video (Person A's ingestion code, called as it is)
# =============================================================================================
def _refresh_search(team):
    """Rebuild Person B's search data after the chunk file changed (the searchers keep working)."""
    ns = team.ns
    ns["DATA_CACHE"].clear()
    data = ns["get_data"](ns["CHUNKING"])
    team.data = data
    for s in (team.searcher, team.searcher_plain, team.vsearcher):
        if s is not None:
            s.data = data
    install_scope(team)


def _merge_chunks(team, video_id: str, new_chunks: list):
    ns = team.ns
    path = ws_dir("chunks") / f"{ns['CHUNKING']}.json"
    chunks = json.loads(path.read_text(encoding="utf-8"))
    chunks = [c for c in chunks if c["video_id"] != video_id]          # adding the same video again replaces it
    offset = max((c["id"] for c in chunks), default=-1) + 1
    for i, c in enumerate(new_chunks):
        c["id"] = offset + i
    chunks += new_chunks
    path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    return len(new_chunks)


def _chunk_and_index(team, video_id, data_, media_path, *, with_visuals, with_captions, log):
    ns = team.ns
    cfg = team.config_a["chunking"]
    segs = ns["get_segments"](video_id)
    log(f"Cutting {len(segs)} sentences into {cfg['window']} second chunks (the setting Person A selected) ...")
    new = ns["finish_chunks"]({video_id: ns["chunk_time_windows"](segs, video_id, cfg["window"], cfg["overlap"])})
    n_frames = 0
    if with_visuals and media_path is not None and team.visuals_on:
        ns["USE_CAPTIONS"] = bool(with_captions)
        log("Taking key frames and indexing them with CLIP (this can take a few minutes) ...")
        key_frames = ns["process_visuals"](media_path, video_id)
        ns["store_frames"](key_frames, data_, video_id)
        ns["attach_visuals_to_chunks"](new, key_frames)
        n_frames = len(key_frames)
    n_new = _merge_chunks(team, video_id, new)
    log("Building the search index (embeddings, BM25, TF-IDF) ...")
    _refresh_search(team)
    minutes = (segs[-1]["start"] + segs[-1]["duration"]) / 60 if segs else 0
    return {"video_id": video_id, "title": data_["title"], "chunks": n_new, "key_frames": n_frames,
            "minutes": round(minutes, 1)}


def ingest_local_file(team, path: Path, *, whisper_size="base", with_visuals=True, with_captions=False, log=print):
    ns = team.ns
    if ns.get("WHISPER_MODEL_SIZE") != whisper_size:
        ns["WHISPER_MODEL_SIZE"] = whisper_size
        ns["_whisper"] = None
    log(f"Transcribing {path.name} with Whisper '{whisper_size}' (Person A's code). This can take a while on a CPU ...")
    data_ = ns["transcribe_file"](path)
    return _chunk_and_index(team, data_["video_id"], data_, path, with_visuals=with_visuals,
                            with_captions=with_captions, log=log)


def youtube_id(url_or_id: str) -> str:
    s = str(url_or_id).strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    m = re.search(r"(?:youtu\.be/|[?&]v=|/embed/|/shorts/|/live/)([A-Za-z0-9_-]{11})", s)
    if not m:
        raise ValueError(f"I cannot find a YouTube video id in: {s}")
    return m.group(1)


def youtube_title(vid: str) -> str:
    try:
        import urllib.parse
        import urllib.request
        u = "https://www.youtube.com/oembed?url=" + urllib.parse.quote(f"https://www.youtube.com/watch?v={vid}", safe="") + "&format=json"
        with urllib.request.urlopen(u, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))["title"]
    except Exception:
        return vid


def _save_youtube_transcript(team, vid: str, segments: list):
    data_ = {"video_id": vid, "title": youtube_title(vid), "source": f"https://www.youtube.com/watch?v={vid}",
             "segments": segments}
    (ws_dir("transcripts") / f"{vid}.json").write_text(json.dumps(data_, ensure_ascii=False, indent=2), encoding="utf-8")
    team.ns["_SEG_CACHE"].pop(vid, None)
    return data_


def download_youtube_video(vid: str, log=print):
    """Small (up to 480p) mp4 for the key frames. Raises RuntimeError if it cannot (YouTube may block this computer)."""
    out_dir = WS_DATA / "media"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{vid}.mp4"
    if target.exists():
        return target
    log("Downloading the video itself (small version) so the pictures can be indexed ...")
    try:
        res = subprocess.run(["yt-dlp", "-f", "best[height<=480][ext=mp4]/best[height<=480]/best", "--no-playlist",
                              "-o", str(out_dir / f"{vid}.%(ext)s"), f"https://www.youtube.com/watch?v={vid}"],
                             capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError("yt-dlp is not installed (run: pip install yt-dlp), so the pictures were skipped.")
    found = sorted(out_dir.glob(f"{vid}.*"))
    if res.returncode != 0 or not found:
        raise RuntimeError("Could not download the video, so the pictures were skipped. Download it yourself and use "
                           "the upload tab. " + res.stderr[-200:])
    return found[0]


def ingest_youtube(team, url: str, *, whisper_size="base", with_visuals=False, with_captions=False, log=print):
    """Option 1: the video's own captions. Option 2 (if there are none or YouTube blocks us): audio + Whisper."""
    vid = youtube_id(url)
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        log("Downloading the captions ...")
        try:                                                    # version 1.x
            raw = YouTubeTranscriptApi().fetch(vid, languages=["en"]).to_raw_data()
        except AttributeError:                                  # older versions
            raw = YouTubeTranscriptApi.get_transcript(vid, languages=["en"])
        segments = [{"text": r["text"].replace("\n", " ").strip(), "start": float(r["start"]),
                     "duration": float(r["duration"])} for r in raw if r["text"].strip()]
        if not segments:
            raise ValueError("the captions are empty")
        data_ = _save_youtube_transcript(team, vid, segments)
    except Exception as e:
        log(f"Captions not available ({type(e).__name__}). Trying the audio with yt-dlp and Whisper ...")
        out_dir = WORKSPACE / "cache" / "youtube_audio"
        out_dir.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(["yt-dlp", "-f", "bestaudio", "-x", "--audio-format", "mp3", "-o",
                              str(out_dir / f"{vid}.%(ext)s"), f"https://www.youtube.com/watch?v={vid}"],
                             capture_output=True, text=True)
        audio = out_dir / f"{vid}.mp3"
        if res.returncode != 0 or not audio.exists():
            raise RuntimeError("Could not get this video. YouTube may be blocking this computer. Download the video yourself "
                               "and add it with the file upload instead. " + res.stderr[-200:])
        ns = team.ns
        if ns.get("WHISPER_MODEL_SIZE") != whisper_size:
            ns["WHISPER_MODEL_SIZE"], ns["_whisper"] = whisper_size, None
        tmp = ns["transcribe_file"](audio)
        (ws_dir("transcripts") / f"{tmp['video_id']}.json").unlink(missing_ok=True)
        data_ = _save_youtube_transcript(team, vid, tmp["segments"])
    media, note = None, None
    if with_visuals and team.visuals_on:
        try:
            media = download_youtube_video(vid, log)
        except RuntimeError as e:
            note = str(e)
            log(note)
    result = _chunk_and_index(team, vid, data_, media, with_visuals=media is not None,
                              with_captions=with_captions, log=log)
    if note:
        result["note"] = note
    return result