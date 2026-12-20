"""Smoke test of the Streamlit website: every page renders and the main buttons work.

Real: Person A's data, Person B's retrieval code (via team_pipeline), Person C's code, the pages.
Stand-ins (tests/stubs_models.py): the big models (MiniLM, reranker, CLIP), so no download is needed.
Run:  python -m pytest video_rag/tests/test_app.py -q
"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(HERE))
pytest.importorskip("streamlit")
pytest.importorskip("chromadb")
pytest.importorskip("faiss")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy, pandas, scipy.sparse, sklearn.feature_extraction.text, cv2, PIL  # noqa: E402,F401  real libraries first
import stubs_models  # noqa: E402

if not (APP_DIR.parent / "ragfinal_nemowahwahwah" / "data" / "chunks" / "fixed20.json").exists():
    pytest.skip("Person A's data folder is not present", allow_module_level=True)

os.environ["RAG_APP_WORKSPACE"] = tempfile.mkdtemp(prefix="ragws_")
stubs_models.install_stubs()
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["Ask", "Explore a video", "Add a video", "Part A: Data and embeddings", "Part B: Retrieval lab",
         "Part C: Answers and agent", "About the project"]
NN = "f_02e7f95aca"


def new_app():
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=240)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    demo = [o for o in at.sidebar.radio(key="engine").options if o.startswith("Extractive")][0]
    at.sidebar.radio(key="engine").set_value(demo).run()
    return at


@pytest.fixture(scope="module")
def app():
    return new_app()


def goto(at, page):
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(app, page):
    goto(app, page)
    assert app.title, f"{page} has no title"


def test_ask_rag_and_agent(app):
    goto(app, "Ask")
    app.text_input(key=[k for k in [e.key for e in app.text_input] if k.startswith("ask_q_")][0]).set_value(
        "How many neurons are in the first layer of the neural network?").run()
    [b for b in app.button if b.label == "Ask"][0].click().run()
    assert not app.exception, [e.value for e in app.exception]
    ans = app.session_state["last_answer"]
    assert ans["status"] in ("answered", "partially_grounded", "not_found")
    app.radio(key="ask_mode").set_value("Agent (bonus)")
    app.run()
    app.text_input(key=[e.key for e in app.text_input if e.key.startswith("ask_q_")][0]).set_value(
        "What story did Jeff pick as the biggest of the year, and what is Jeff watching for next year?").run()
    [b for b in app.button if b.label == "Ask"][0].click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert app.session_state["last_answer"].get("trace")


def test_part_b_search(app):
    goto(app, "Part B: Retrieval lab")
    app.text_input[0].set_value("What is the sigmoid function?").run()
    [b for b in app.button if b.key == "b_go"][0].click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert app.session_state["b_result"]["moments"]


def test_part_c_tabs(app):
    goto(app, "Part C: Answers and agent")
    for key, qkey, q in [("c_prompt_go", "c_prompt_text_0", "How many neurons are in the first layer?"),
                         ("c_ground_go", "c_ground_text_0", "How many neurons are in the first layer?"),
                         ("c_err_off_go", None, None), ("c_err_fail_go", None, None),
                         ("c_agent_go", "c_agent_text_0", "What is the sigmoid function and what is the bias?")]:
        if qkey:
            app.text_input(key=qkey).set_value(q).run()
        btn = [b for b in app.button if b.key == key]
        assert btn and not btn[0].disabled, key
        btn[0].click().run()
        assert not app.exception, (key, [e.value for e in app.exception])


def test_about_completeness(app):
    goto(app, "About the project")
    assert any("Everything was found" in s.value or "not found" in s.value for s in list(app.success) + list(app.warning))
