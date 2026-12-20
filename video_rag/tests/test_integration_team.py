"""Integration test: Person C's code on the REAL Person A data and Person B retrieval code.

Real: A's chunks/transcripts/questions, B's hybrid search, FAISS, cross-encoder reranker, moments,
no-match threshold, CLIP frame search (ChromaDB), A's transcript_text_at.
Stand-ins: the LLM (extractive_fake_llm) and the NLI model (FakeGrounder), so no large download is needed.
The point is to check the interfaces between the teammates' code and Person C's code, not answer quality.

Slow (loads MiniLM, the reranker and CLIP). Skipped when the packages or data are missing.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("sentence_transformers")
pytest.importorskip("chromadb")
pytest.importorskip("faiss")
import person_c as pc  # noqa: E402
import team_pipeline as tp  # noqa: E402

if not (tp.A_DIR / "data" / "chunks" / "fixed20.json").exists():
    pytest.skip("Person A's data folder is not present", allow_module_level=True)

NN = "f_02e7f95aca"          # neural_network (test video)


@pytest.fixture(scope="module")
def team():
    cwd = os.getcwd()
    t = tp.load_team_pipeline(use_visuals=True, verbose=False)
    yield t
    os.chdir(cwd)


@pytest.fixture(scope="module")
def answerer(team):
    llm = pc.extractive_fake_llm()
    return pc.RAGAnswerer(team.searcher, llm, pc.FakeGrounder(), team.vsearcher, pc.CConfig(),
                          link_fn=team.ns["video_link"])


def test_pipeline_uses_person_a_configuration(team):
    assert team.ns["CHUNKING"] == team.config_a["chunking"]["name"] == "fixed20"
    assert len(team.questions) == 31 and {q["source"] for q in team.questions} == {"person_A", "person_C"}
    assert team.threshold is not None and team.vsearcher is not None


def test_moments_have_person_b_format(team):
    ms = team.searcher.find_moments("How many neurons are in the first layer?", video_id=NN)
    assert ms
    for m in ms:
        assert {"video_id", "title", "start", "end", "text", "score", "chunk_ids", "confidence", "no_match"} <= set(m)
        assert m["video_id"] == NN and m["end"] > m["start"]
    vs = team.vsearcher.find_moments("What is shown on the diagram?", video_id=NN)
    assert vs and all("frames" in m for m in vs)


def test_ask_maps_citations_to_real_moments(team, answerer):
    q = next(x for x in team.questions if x["qid"] == "q001")
    ans = answerer.ask(q["question"], q["video_id"])
    assert ans["status"] in ("answered", "partially_grounded")
    starts = {round(m["start"], 2) for m in ans["moments"]}
    assert ans["sources"] and all(round(s["start"], 2) in starts for s in ans["sources"])
    assert all(s["label"] == pc.format_timestamp(s["start"]) for s in ans["sources"])
    row = pc.score_record({"answer": ans}, q, team.ns["is_hit"])
    assert row["evidence_hit"] is True                       # B's retrieval finds 784 neurons at 3:11-4:29


def test_visual_question_goes_to_visual_searcher(answerer):
    llm = answerer.llm
    n0 = len(llm.calls)
    ans = answerer.ask("What words appear on the diagram when the speaker talks about learning?", NN)
    assert ans["search_mode"] == "text+visual"
    if ans["status"] != "not_found":
        assert "On screen (automatic description)" in llm.calls[n0]["messages"][1]["content"]


def test_no_match_gate_with_real_threshold(team, answerer):
    for q in [x for x in team.questions if x["qtype"] == "off-topic"]:
        n0 = len(answerer.llm.calls)
        ans = answerer.ask(q["question"], q["video_id"])
        if all(m["no_match"] for m in ans["moments"]) or not ans["moments"]:
            assert ans["status"] == "not_found" and len(answerer.llm.calls) == n0


def test_read_window_is_person_a_function(team):
    text = team.ns["transcript_text_at"](NN, 191, 230, pad=0)
    assert "784" in text


def test_agent_runs_on_real_retrieval(team, answerer):
    agent = pc.VideoAgent(answerer, read_window=team.ns["transcript_text_at"])
    q = next(x for x in team.questions if x["qid"] == "c018")
    ans = agent.run(q["question"], q["video_id"])
    assert ans["plan_source"] == "rules" and ans["plan"]["type"] == "multi-part"
    tools = [t["tool"] for t in ans["trace"] if t["kind"] == "tool"]
    assert tools.count("search_transcript") + tools.count("search_visual") >= 2
    assert ans["steps_used"] <= agent.cfg.agent_max_steps
    assert all(s["video_id"] == NN for s in ans["sources"])


def test_metrics_pipeline_on_real_answers(team, answerer):
    qs = [q for q in team.questions if q["split"] == "test"][:6]
    rows, recs = pc.run_system("dry", lambda q: answerer.ask(q["question"], q["video_id"]), qs,
                               team.ns["is_hit"], answerer.llm, compute_bertscore=False, verbose=False)
    s = pc.summarize_scores(rows)
    assert s["n_questions"] == 6 and s["abstention_acc"] is not None
    assert pc.records_to_jsonable(recs)
