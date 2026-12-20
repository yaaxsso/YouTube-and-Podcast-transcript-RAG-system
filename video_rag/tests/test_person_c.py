"""Unit tests for Person C (run: python -m pytest video_rag/tests -q).

They use small fakes instead of the real models so they are fast and deterministic:
- FakeSearcher returns moments in exactly Person B's moment format,
- FakeLLM returns scripted text (or fails on purpose),
- FakeGrounder scores entailment by word overlap.
The real models are exercised by the integration run in the Person C notebook.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import person_c as pc  # noqa: E402


# ---------------------------------------------------------------------------- fixtures / fakes
def moment(start, end, text, conf=0.9, no_match=False, vid="vidA", frames=None, title="Neural networks"):
    m = {"video_id": vid, "title": title, "start": start, "end": end, "text": text, "score": conf,
         "chunk_ids": [1], "confidence": conf, "no_match": no_match}
    if frames is not None:
        m["frames"] = frames
    return m


class FakeSearcher:
    """Mimics B's MomentSearcher.find_moments(question, video_id=None, k=3)."""

    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def find_moments(self, question, video_id=None, k=3):
        self.calls.append({"question": question, "video_id": video_id})
        return self.fn(question, video_id)


LAYERS = moment(191.2, 239.8, "So all of these 784 neurons make up the first layer of our network. "
                              "Now jumping over to the last layer, this has 10 neurons, each representing "
                              "one of the digits.")
SIGMOID = moment(625.0, 693.0, "A common function that does this is called the sigmoid function. "
                               "That additional number is called the bias.")
OFF = moment(900.0, 930.0, "Thank you very much to everyone supporting these videos on Patreon.",
             conf=0.001, no_match=True)
FRAME_M = moment(960.0, 990.0, "How does this network learn the appropriate weights and biases.", conf=0.7,
                 frames=[{"video_id": "vidA", "time": 974.0, "frame_path": "x.jpg",
                          "caption": "a diagram with the words train in progress", "score": 0.3}])


def make(searcher_fn, llm, vsearcher_fn=None, grounder=None, **cfg):
    s = FakeSearcher(searcher_fn)
    v = FakeSearcher(vsearcher_fn) if vsearcher_fn else None
    a = pc.RAGAnswerer(s, llm, grounder or pc.FakeGrounder(), v, pc.CConfig(**cfg))
    return a, s, v


# ---------------------------------------------------------------------------- helpers
def test_format_timestamp():
    assert pc.format_timestamp(340.5) == "5:40"
    assert pc.format_timestamp(5) == "0:05"
    assert pc.format_timestamp(3725) == "1:02:05"


def test_normalize_citations_drops_invalid_and_moves_markers():
    text, invalid = pc.normalize_citations("It has 784 neurons. [1, 7] The last has 10 [2].", 2)
    assert invalid == [7]
    assert text == "It has 784 neurons [1]. The last has 10 [2]."
    assert pc.citations_in(text) == [1, 2]


def test_split_multi_part():
    q = ("How many neurons are in the first and final layers, and approximately how many weights "
         "and biases does the entire network contain?")
    subs = pc.split_multi_part(q)
    assert len(subs) == 2 and subs[1].startswith("Approximately how many weights")
    assert pc.split_multi_part("What is the sigmoid function?") == ["What is the sigmoid function?"]


def test_needs_visual():
    assert pc.needs_visual("What words are shown on the diagram?")
    assert not pc.needs_visual("How many neurons are in the first layer?")


# ---------------------------------------------------------------------------- 1. sufficient transcript evidence
def test_sufficient_transcript_evidence():
    llm = pc.FakeLLM(["The first layer has 784 neurons [1]. The last layer has 10 neurons [1]."])
    a, s, v = make(lambda q, vid: [LAYERS, SIGMOID], llm)
    ans = a.ask("How many neurons are in the first and last layer?", video_id="vidA")
    assert ans["status"] == "answered" and ans["grounded"] is True
    assert len(ans["sources"]) == 1                                   # duplicates removed
    src = ans["sources"][0]
    assert src["start"] == 191.2 and src["label"] == "3:11"         # time comes from the moment, in code
    assert s.calls[0]["video_id"] == "vidA"
    assert ans["search_mode"] == "text"
    # the prompt numbers the evidence and contains no timestamps
    prompt = llm.calls[0]["messages"][1]["content"]
    assert "[1] From" in prompt and "3:11" not in prompt


def test_model_written_times_are_removed():
    llm = pc.FakeLLM(["At 3:11 the speaker says the first layer has 784 neurons [1]."])
    a, _, _ = make(lambda q, vid: [LAYERS], llm)
    ans = a.ask("How many neurons are in the first layer?")
    assert "3:11" not in ans["answer"]


# ---------------------------------------------------------------------------- 2. visual evidence
def test_visual_question_uses_visual_searcher_and_captions():
    llm = pc.FakeLLM(["The diagram shows the words train in progress [1]."])
    a, s, v = make(lambda q, vid: [LAYERS], llm, vsearcher_fn=lambda q, vid: [FRAME_M])
    ans = a.ask("What words are shown on the diagram about learning?")
    assert ans["search_mode"] == "text+visual" and len(v.calls) == 1 and len(s.calls) == 0
    assert "On screen (automatic description): a diagram with the words train in progress" in \
        llm.calls[0]["messages"][1]["content"]
    assert ans["grounded"] is True                                    # supported by the caption premise
    assert ans["sources"][0]["label"] == "16:00"


# ---------------------------------------------------------------------------- 3. transcript + visual evidence
def test_answer_needing_transcript_and_visual_evidence():
    llm = pc.FakeLLM(["The network must learn weights and biases [1]. "
                      "The diagram shows the words train in progress [1]."])
    a, _, _ = make(lambda q, vid: [LAYERS], llm, vsearcher_fn=lambda q, vid: [FRAME_M])
    ans = a.ask("What does the network learn and what is shown on the diagram?")
    sents = ans["grounding"]["sentences"]
    assert len(sents) == 2 and all(x["supported"] for x in sents)


def test_agent_uses_both_tools_for_mixed_question():
    def plan_then_answer(messages):
        sys_prompt = messages[0]["content"]
        if sys_prompt.startswith("You are the planner"):
            return ('{"type": "multi-part", "sub_questions": ["How many neurons are in the first layer?", '
                    '"What words are shown on the training diagram?"], "needs_visual": true}')
        return "The first layer has 784 neurons [1]. The diagram shows the words train in progress [2]."
    llm = pc.FakeLLM(fn=plan_then_answer)
    a, s, v = make(lambda q, vid: [LAYERS], llm,
                   vsearcher_fn=lambda q, vid: [FRAME_M] if "diagram" in q else [LAYERS])
    ans = pc.VideoAgent(a).run("How many neurons are in the first layer and what is shown on the diagram?")
    assert ans["plan_source"] == "llm" and ans["plan"]["type"] == "multi-part"
    tools = [t["tool"] for t in ans["trace"] if t["kind"] == "tool"]
    assert tools.count("search_visual") == 2
    assert ans["grounded"] is True and {x["label"] for x in ans["sources"]} == {"3:11", "16:00"}


# ---------------------------------------------------------------------------- 4. insufficient evidence
def test_insufficient_evidence_llm_refuses():
    llm = pc.FakeLLM([pc.NOT_FOUND_TEXT])
    a, _, _ = make(lambda q, vid: [SIGMOID], llm)
    ans = a.ask("Who won the 2018 World Cup?")
    assert ans["status"] == "not_found" and ans["sources"] == []
    assert "LLM said" in ans["reason"]


def test_unsupported_sentence_is_flagged():
    llm = pc.FakeLLM(["The first layer has 784 neurons [1]. It was invented by Google in 2015 [1]."])
    a, _, _ = make(lambda q, vid: [LAYERS], llm)
    ans = a.ask("Tell me about the first layer")
    assert ans["status"] == "partially_grounded" and ans["grounded"] is False
    flags = [x["supported"] for x in ans["grounding"]["sentences"]]
    assert flags == [True, False]
    assert any("not supported" in w for w in ans["warnings"])


# ---------------------------------------------------------------------------- 5. no-match / empty retrieval
def test_no_match_never_calls_llm():
    llm = pc.FakeLLM(["should never be used"])
    a, _, _ = make(lambda q, vid: [OFF], llm)
    ans = a.ask("What does the video say about the stock market?")
    assert ans["status"] == "not_found" and llm.calls == []
    assert "no-match threshold" in ans["reason"]


def test_empty_retrieval():
    llm = pc.FakeLLM(["x"])
    a, _, _ = make(lambda q, vid: [], llm)
    ans = a.ask("anything")
    assert ans["status"] == "not_found" and llm.calls == []


def test_low_confidence_warning():
    weak = dict(LAYERS, confidence=0.01)
    llm = pc.FakeLLM(["The first layer has 784 neurons [1]."])
    a, _, _ = make(lambda q, vid: [weak], llm)
    ans = a.ask("How many neurons are in the first layer?")
    assert any("low retrieval confidence" in w for w in ans["warnings"])


# ---------------------------------------------------------------------------- 6. LLM failure
def test_llm_failure_returns_timestamps():
    a, _, _ = make(lambda q, vid: [LAYERS, SIGMOID], pc.FakeLLM(fail=True))
    ans = a.ask("How many neurons are in the first layer?")
    assert ans["status"] == "llm_error" and ans["grounded"] is False
    assert [x["label"] for x in ans["sources"]] == ["3:11", "10:25"]
    assert "could not be generated" in ans["answer"]


def test_agent_survives_llm_failure():
    a, _, _ = make(lambda q, vid: [LAYERS], pc.FakeLLM(fail=True))
    ans = pc.VideoAgent(a).run("How many neurons are in the first layer?")
    assert ans["plan_source"] == "rules"                              # planner failed -> rule router
    assert ans["status"] == "llm_error" and ans["sources"]


# ---------------------------------------------------------------------------- 7. agent retry
def test_agent_retries_after_weak_evidence():
    weak = dict(SIGMOID, confidence=0.02)

    def search(q, vid):
        return [LAYERS] if "neurons" in q.lower() and "input" in q.lower() else [weak]

    def llm_fn(messages):
        sp = messages[0]["content"]
        if sp.startswith("You are the planner"):
            return '{"type": "simple", "sub_questions": ["x y z"], "needs_visual": false}'
        if sp.startswith("Rewrite"):
            return "number of neurons in the input layer"
        return "The first layer has 784 neurons [1]."
    a, s, _ = make(search, pc.FakeLLM(fn=llm_fn))
    ans = pc.VideoAgent(a).run("How big is the first layer?")
    kinds = [t["detail"] for t in ans["trace"] if t["kind"] == "decision"]
    assert any("retry: rephrase the query" in d for d in kinds)
    assert len(s.calls) == 2 and s.calls[1]["question"] == "number of neurons in the input layer"
    assert ans["status"] == "answered" and ans["sources"][0]["label"] == "3:11"


def test_agent_searches_all_videos_when_video_has_nothing():
    other = dict(LAYERS, video_id="vidB")
    s_fn = lambda q, vid: [OFF] if vid == "vidA" else [other]
    llm = pc.FakeLLM(fn=lambda m: "not json" if m[0]["content"].startswith("You are the planner")
                     else "The first layer has 784 neurons [1].")
    a, s, _ = make(s_fn, llm)
    ans = pc.VideoAgent(a).run("How many neurons are in the first layer?", video_id="vidA")
    assert [c["video_id"] for c in s.calls][-1] is None
    assert ans["sources"][0]["video_id"] == "vidB"


def test_agent_reports_not_found_after_retries():
    llm = pc.FakeLLM(fn=lambda m: "{bad json")
    a, s, _ = make(lambda q, vid: [OFF], llm, agent_max_retries=2)
    ans = pc.VideoAgent(a).run("Who won the 2018 World Cup?")
    assert ans["status"] == "not_found" and len(s.calls) == 3       # 1 search + 2 retries, then stop
    assert ans["stopped_reason"] is None


# ---------------------------------------------------------------------------- 8. iteration limit
def test_agent_stops_at_step_limit():
    weak = dict(LAYERS, confidence=0.02)
    llm = pc.FakeLLM(fn=lambda m: "The first layer has 784 neurons [1]." if m[0]["content"].startswith(
        "You answer") else "{}")
    a, s, _ = make(lambda q, vid: [weak], llm, agent_max_steps=3, agent_max_retries=5)
    ans = pc.VideoAgent(a).run("How many neurons are in the first layer?")
    assert ans["stopped_reason"] == "step_limit"
    assert ans["steps_used"] <= 3
    assert any(t["kind"] == "stop" for t in ans["trace"])


def test_agent_with_tiny_budget_answers_not_found():
    a, s, _ = make(lambda q, vid: [LAYERS], pc.FakeLLM(["{}"]), agent_max_steps=1)
    ans = pc.VideoAgent(a).run("How many neurons are in the first layer?")
    assert ans["status"] == "not_found" and s.calls == []
    assert "step limit" in ans["reason"]


# ---------------------------------------------------------------------------- agent verification / errors
def test_agent_verify_then_trim_unsupported_sentence():
    llm = pc.FakeLLM(fn=lambda m: "{}" if m[0]["content"].startswith("You are the planner") else
                     "The first layer has 784 neurons [1]. It was invented by Google in 2015 [1].")
    a, _, _ = make(lambda q, vid: [LAYERS], llm)
    ans = pc.VideoAgent(a).run("How many neurons are in the first layer?")
    assert ans["status"] == "answered_trimmed" and ans["grounded"] is True
    assert "Google" not in ans["answer"]
    assert any(t["kind"] == "verify" for t in ans["trace"])


def test_agent_tool_error_is_logged_not_raised():
    def boom(q, vid):
        raise RuntimeError("index missing")
    a, _, _ = make(boom, pc.FakeLLM(["{}"]), agent_max_retries=1)
    ans = pc.VideoAgent(a).run("How many neurons are in the first layer?")
    assert ans["status"] == "not_found"
    assert any(t["kind"] == "error" and "index missing" in t["detail"] for t in ans["trace"])


def test_agent_read_window_expands_weak_evidence():
    weak = dict(LAYERS, confidence=0.2)
    calls = []

    def reader(vid, s, e, pad=0):
        calls.append((vid, s, e))
        return "wider transcript text with 784 neurons in the first layer"
    llm = pc.FakeLLM(fn=lambda m: "{}" if m[0]["content"].startswith("You are the planner") else
                     ("first layer neurons" if m[0]["content"].startswith("Rewrite") else
                      "The first layer has 784 neurons [1]."))
    a, _, _ = make(lambda q, vid: [weak], llm, agent_max_retries=1)
    ans = pc.VideoAgent(a, read_window=reader).run("How many neurons are in the first layer?")
    assert calls and calls[0][1] == pytest.approx(171.2)
    assert ans["moments"][0].get("expanded") is True


# ---------------------------------------------------------------------------- metrics
def test_metrics_citation_and_abstention():
    q_ans = {"qid": "q1", "qtype": "factual", "video_id": "vidA", "ranges": [(199, 239)],
             "reference_answer": "The first layer contains 784 neurons."}
    q_off = {"qid": "q2", "qtype": "off-topic", "video_id": "vidA", "ranges": [], "reference_answer": ""}
    good = {"status": "answered", "answer": "The first layer has 784 neurons [1].", "grounded": True,
            "sources": [pc.make_source(1, LAYERS), pc.make_source(2, SIGMOID)], "moments": [LAYERS, SIGMOID],
            "grounding": {"faithfulness": 1.0}}
    refused = {"status": "not_found", "answer": pc.NOT_FOUND_TEXT, "grounded": True, "sources": [], "moments": []}
    r1 = pc.score_record({"answer": good}, q_ans)
    r2 = pc.score_record({"answer": refused}, q_off)
    assert r1["citation_precision"] == 0.5 and r1["citation_hit"] is True and r1["evidence_hit"] is True
    assert r1["correct_abstention_decision"] and r2["correct_abstention_decision"]
    s = pc.summarize_scores([dict(r1, rougeL=0.8), r2])
    assert s["abstention_acc"] == 1.0 and s["offtopic_refusal_rate"] == 1.0 and s["false_refusal_rate"] == 0.0


def test_rouge_l():
    pytest.importorskip("rouge_score")
    assert pc.rouge_l("the first layer has 784 neurons", "The first layer contains 784 neurons.") > 0.6
    assert pc.rouge_l("", "abc") == 0.0


def test_run_system_records_exceptions():
    q = {"qid": "q1", "qtype": "factual", "video_id": "v", "ranges": [(0, 10)], "reference_answer": "x",
         "question": "?"}

    def broken(_):
        raise ValueError("boom")
    rows, recs = pc.run_system("broken", broken, [q], compute_bertscore=False, verbose=False)
    assert recs[0]["answer"]["status"] == "system_error" and rows[0]["citation_hit"] is False
