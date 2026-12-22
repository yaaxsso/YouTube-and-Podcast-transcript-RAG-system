"""Video RAG: the team's website (Streamlit).

Run from the repository root:

    streamlit run video_rag/app.py

Pages
-----
Ask                     the whole pipeline: question -> moments -> cited answer -> player (RAG or agent)
Explore a video         read the transcript, search it, look at the key frames, play any moment
Add a video             upload a video or audio file, or give a YouTube link (Person A's ingestion)
Part A                  data and embeddings: dataset, chunking, representations, model comparison
Part B                  retrieval lab: BM25, dense, hybrid, reranker, moments, ablation table
Part C                  answers: prompt, citations, grounding check, agent, answer metrics
About                   how the parts fit together and the course requirements
"""
import os
import sys
from pathlib import Path

import streamlit as st

# Streamlit finds app.py again on every rerun through the folder you started it from. Person B's code changes the
# current folder (it works with relative paths), which made Streamlit look for app.py inside app_workspace. So we
# remember the launch folder once and put it back at the end of every run (see the try/finally at the bottom).
LAUNCH_CWD = os.environ.setdefault("VIDEO_RAG_LAUNCH_CWD", os.getcwd())

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

st.set_page_config(page_title="Video RAG", page_icon="🎬", layout="wide")

import app_core as core                                                      # noqa: E402
from app_pages import about, add_video, ask, explore, part_a, part_b, part_c  # noqa: E402

PAGES = {
    "Ask": ask.render,
    "Explore a video": explore.render,
    "Add a video": add_video.render,
    "Part A: Data and embeddings": part_a.render,
    "Part B: Retrieval lab": part_b.render,
    "Part C: Answers and agent": part_c.render,
    "About the project": about.render,
}


def sidebar_settings() -> dict:
    st.sidebar.title("Video RAG")
    st.sidebar.caption("Ask questions about your own videos, podcasts and talks. Every answer links to the moment it came from.")
    if "page" not in st.session_state:               # first visit: no video of yours yet -> start where you can drop one
        st.session_state["page"] = "Ask" if core.count_user_videos() else "Add a video"
    page = st.sidebar.radio("Go to", list(PAGES), key="page")
    include_samples = st.sidebar.checkbox("Also search the team's sample videos", value=False, key="include_samples",
                                          help="Off: the Ask and Explore pages only work on the videos you added. "
                                               "On: the team's 3 sample videos are included as well.")
    with st.sidebar.expander("Answer settings (Person C)", expanded=False):
        engine = st.radio("Answer engine", [core.ENGINE_REAL, core.ENGINE_DEMO], key="engine",
                          help="The real model writes a new answer from the evidence. The demo only picks sentences "
                               "from the evidence, so it needs no download and is instant (good for testing the site).")
        use_nli = st.checkbox("Check that every sentence is supported (NLI model)", key="use_nli",
                              value=False, help="Downloads a small model the first time.")
        style = st.selectbox("Answer style", ["Short (v2, Person C's choice)", "Short (v1)", "Detailed explanation (slower)"],
                            key="answer_style", index=2,
                            help="Short: 1 to 3 sentences with citations. Detailed: 4 to 6 sentences that explain the answer "
                                  "step by step in simple words (it takes longer to write).")
        prompt_version = {"Short (v2, Person C's choice)": "v2", "Short (v1)": "v1",
                          "Detailed explanation (slower)": "explain"}[style]
        temperature = st.select_slider("Temperature", [0.0, 0.3], value=0.0, key="temperature",
                                       help="0 gives the same answer every time.")
        fast_plan = st.checkbox("Fast agent planner (rules instead of the language model)", value=True, key="fast_plan",
                    help="The agent plans with Person C's rule-based router instead of asking the language model "
                        "to write a plan. Much faster on a CPU. Untick for the full LLM planner.")
        top_k = st.slider("Moments per search", 1, 5, 5, key="top_k")
        max_moments = st.slider("Moments given to the model", 1, 5, 5, key="max_moments")
    return {"page": page, "engine": engine, "use_nli": use_nli, "prompt_version": prompt_version,
            "temperature": temperature, "top_k": top_k, "max_moments": max_moments,
            "include_samples": include_samples, "fast_plan": fast_plan}


def main():
    settings = sidebar_settings()
    settings["cfg"] = core.make_config(settings)
    # the Ask page searches only the videos you added (the lab pages keep working on the team's data)
    core.set_scope(restrict=settings["page"] == "Ask", include_samples=settings["include_samples"])

    try:
        team = core.load_team(True)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:                       # missing packages are the usual cause
        st.error("The pipeline could not be loaded. Install the packages with "
                 "`pip install -r video_rag/requirements-app.txt` and start the app again.")
        st.exception(e)
        st.stop()

    with st.sidebar:
        st.markdown("---")
        mine = core.list_videos(team, active_only=True)
        n_mine = len([v for v in mine if v["set"] == "yours"])
        st.caption(f"{n_mine} of your videos" + (f" (+ {len(mine) - n_mine} team samples)" if len(mine) > n_mine else "")
                   + f" | {'pictures on' if team.visuals_on else 'pictures off'}")
        if team.visual_error:
            st.caption("Picture search is off: " + team.visual_error)

    core.enter_workspace()                       # Person B's code needs the workspace as the current folder
    PAGES[settings["page"]](team, settings)


try:
    main()
finally:
    os.chdir(LAUNCH_CWD)                         # always give Streamlit its folder back, even after st.stop() or an error