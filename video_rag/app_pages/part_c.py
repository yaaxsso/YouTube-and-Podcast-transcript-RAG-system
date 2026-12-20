"""Part C: answers. Prompt design, grounding check, error handling, agent, answer metrics, unit tests."""
import dataclasses
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

import app_core as core
import person_c as pc

fmt = core.fmt
TESTS_DIR = core.APP_DIR / "tests"
METRIC_COLS = ["n_questions", "evidence_hit", "citation_hit", "citation_precision", "faithfulness", "grounded_rate",
               "rougeL", "bertscore_f1", "abstention_acc", "offtopic_refusal_rate", "false_refusal_rate",
               "llm_calls", "latency_s"]


def render(team, S):
    st.title("Part C: Answers, citations, agent and answer metrics")
    st.write("Person C turns the moments from Person B into a short answer that cites its evidence, checks every sentence "
             "against that evidence, refuses when the video does not contain the answer, and (bonus) runs an agent that plans, "
             "searches several times and verifies itself. Person C never searches by itself: it calls Person B's searchers.")
    if S["engine"] != core.ENGINE_REAL:
        st.warning("The sidebar is set to the extractive demo engine. It is fine for checking that the pages work, "
                   "but the numbers it produces are NOT results. Choose the real model in the sidebar for the report.")
    t1, t2, t3, t4, t5, t6 = st.tabs(["Prompt (C1)", "Grounding check (C2)", "Error handling", "Agent (C3)",
                                      "Answer metrics (C4)", "Unit tests"])
    with t1:
        prompt_tab(team, S)
    with t2:
        grounding_tab(team, S)
    with t3:
        errors_tab(team, S)
    with t4:
        agent_tab(team, S)
    with t5:
        metrics_tab(team, S)
    with t6:
        tests_tab()


def _question_picker(team, key, kinds=None, video_id=None):
    qs = [q for q in team.questions if (kinds is None or q["qtype"] in kinds) and video_id in (None, q["video_id"])]
    options = ["(write your own)"] + [f"[{q['qid']}] {q['question']}" for q in qs]
    pick = st.selectbox("Question", options, key=f"{key}_pick")
    chosen = None if pick == options[0] else qs[options.index(pick) - 1]
    text = st.text_input("Question text", value=chosen["question"] if chosen else "", key=f"{key}_text_{options.index(pick)}")
    return text.strip(), (chosen["video_id"] if chosen else None), chosen


# ---------------------------------------------------------------------------------------------
def prompt_tab(team, S):
    cfg = core.make_config(S)
    st.markdown("**What the language model sees.** Numbered evidence (transcript text plus, for picture questions, the automatic "
                "description of the frames on screen), then the question. Times are left out on purpose, so the model can only "
                "cite `[n]`; the timestamps and links are added by code afterwards.")
    c1, c2 = st.columns(2)
    c1.markdown("**Prompt v1** (short)")
    c1.code(pc.PROMPTS["v1"], language=None)
    c2.markdown("**Prompt v2** (strict rules)")
    c2.code(pc.PROMPTS["v2"], language=None)

    text, video_id, _ = _question_picker(team, "c_prompt", video_id=None)
    version = st.radio("Show the messages for prompt", ["v1", "v2"], index=1, horizontal=True, key="c_prompt_ver")
    if text and st.button("Build the messages", key="c_prompt_go"):
        moments, mode = (team.vsearcher if team.vsearcher and pc.needs_visual(text) else team.searcher).find_moments(
            text, video_id=video_id, k=cfg.top_k), None
        usable = [m for m in moments if not m.get("no_match")][: cfg.max_moments]
        if not usable:
            st.info("Person B found no good match, so Person C would answer 'not found' without calling the model.")
        else:
            for m in pc.build_messages(text, usable, version, cfg.max_evidence_chars):
                st.markdown(f"**{m['role'].upper()}**")
                st.code(m["content"], language=None)

    st.markdown("---")
    st.markdown("**Choosing the prompt and the temperature (on the development questions only).** Retrieval runs once per question, "
                "then every (prompt, temperature) pair generates an answer. The rule was fixed in advance: highest faithfulness, "
                "then abstention accuracy, then ROUGE-L.")
    saved = core.OUTPUTS / "c1_prompt_comparison_dev.csv"
    if st.button("Run the prompt comparison on the development questions", key="c_c1_go"):
        dev_qs = [q for q in team.questions if q["split"] == "dev"]
        try:
            answerer, llm, nli, notes = core.get_answerer(team, S)
            for n in notes:
                st.warning(n)
            with st.spinner(f"Generating {len(dev_qs) * 4} answers ..."):
                rows = pc.compare_prompt_settings(answerer, dev_qs, versions=("v1", "v2"), temperatures=(0.0, 0.3),
                                                  is_hit=team.ns["is_hit"], verbose=False)
            df = pd.DataFrame(rows).set_index("system")
            core.OUTPUTS.mkdir(parents=True, exist_ok=True)
            df.to_csv(saved)
            best = pc.choose_prompt_setting(rows)
            st.session_state["c1_best"] = best
        except Exception as e:
            st.error("The comparison failed.")
            st.exception(e)
    if saved.exists():
        df = pd.read_csv(saved).set_index("system")
        cols = [c for c in ["faithfulness", "grounded_rate", "abstention_acc", "offtopic_refusal_rate", "false_refusal_rate",
                            "citation_hit", "rougeL", "latency_s"] if c in df.columns]
        st.dataframe(df[cols].round(3))
        if "c1_best" in st.session_state:
            v, t = st.session_state["c1_best"]
            st.success(f"Chosen on the development questions: prompt {v}, temperature {t}")
    else:
        st.caption("No saved comparison yet.")


# ---------------------------------------------------------------------------------------------
def grounding_tab(team, S):
    cfg = core.make_config(S)
    st.markdown("**Is every sentence supported?** Each sentence of the answer is tested against the moments it cites with a "
                "Natural Language Inference model (P(evidence entails sentence)). A sentence below the threshold is flagged. "
                "Try it on a deliberately wrong answer.")
    text, video_id, chosen = _question_picker(team, "c_ground", kinds=["factual", "explanation", "multi-part"])
    default = "The first layer has 784 neurons [1]. The network was invented in 1995 by a team at Google [1]."
    answer_text = st.text_area("Answer to check (use [1], [2] for the evidence numbers)", value=default, key="c_ground_text")
    if text and st.button("Check the grounding", key="c_ground_go"):
        moments = [m for m in team.searcher.find_moments(text, video_id=video_id, k=cfg.top_k) if not m.get("no_match")]
        if not moments:
            st.info("Person B found no usable evidence for this question.")
            return
        grounder, label = None, ""
        if S["use_nli"]:
            try:
                grounder, label = core.load_nli(cfg.nli_name), "real NLI model"
            except Exception as e:
                st.warning(f"The NLI model could not be loaded ({type(e).__name__}). Using the word-overlap stand-in.")
        if grounder is None:
            grounder, label = pc.FakeGrounder(), "word-overlap stand-in (tick the NLI box in the sidebar for the real check)"
        clean, invalid = pc.normalize_citations(answer_text, len(moments))
        g = pc.check_grounding(clean, moments, grounder, cfg.entail_threshold)
        st.caption(f"Checked with: {label}. Threshold {cfg.entail_threshold}.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Grounded", "yes" if g["grounded"] else "no")
        c2.metric("Faithfulness", "n/a" if g["faithfulness"] is None else f"{g['faithfulness']:.2f}")
        c3.metric("Sentences checked", g["n_checked"])
        st.dataframe(pd.DataFrame([{"sentence": s["sentence"], "cited": s["cited"],
                                    "P(entailment)": None if s["entailment"] is None else round(s["entailment"], 2),
                                    "supported": s["supported"]} for s in g["sentences"]]), hide_index=True)
        if invalid:
            st.warning(f"Citation numbers {sorted(set(invalid))} do not exist and were dropped.")
        with st.expander("Evidence used"):
            for i, m in enumerate(moments, 1):
                st.markdown(f"**[{i}] {fmt(m['start'])} to {fmt(m['end'])}**")
                st.write(m["text"])


# ---------------------------------------------------------------------------------------------
def errors_tab(team, S):
    cfg = core.make_config(S)
    st.markdown("**What happens when something fails?** Three situations, each handled in code, never by a crash:")
    st.markdown("- the best moment is below Person B's no-match threshold -> 'not found', the model is **not called** (cannot invent an answer)\n"
                "- the model says the evidence does not answer the question -> 'not found'\n"
                "- the language model itself fails -> the user still gets the relevant timestamps")
    st.markdown("**1. An off-topic question**")
    q_off = st.text_input("Off-topic question", "What does the video say about the stock market crash of 2008?", key="c_err_off")
    if st.button("Ask it", key="c_err_off_go"):
        a = pc.RAGAnswerer(team.searcher, pc.extractive_fake_llm(), None, team.vsearcher, cfg, link_fn=team.ns["video_link"])
        ans = a.ask(q_off)
        core.show_answer_card(team, ans, prefix="c_err_off")
    st.markdown("**2. The language model fails (simulated)**")
    q_fail = st.text_input("Question", "How many neurons are in the first layer of the neural network?", key="c_err_fail")
    if st.button("Ask it with a broken model", key="c_err_fail_go"):
        a = pc.RAGAnswerer(team.searcher, pc.FakeLLM(fail=True), None, team.vsearcher, cfg, link_fn=team.ns["video_link"])
        ans = a.ask(q_fail)
        core.show_answer_card(team, ans, prefix="c_err_fail")
    core.player_panel()


# ---------------------------------------------------------------------------------------------
def agent_tab(team, S):
    st.markdown("**The agent (bonus).** Plan -> choose tools -> search -> evaluate the evidence -> retry with a reworded query -> "
                "answer -> verify with the NLI check -> repair. It has a hard step budget and logs every step.")
    st.markdown("Tools: `search_transcript` and `search_visual` (Person B), `read_window` (Person A's `transcript_text_at`), "
                "`summarize_window` (LLM).")
    text, video_id, _ = _question_picker(team, "c_agent", kinds=["multi-part", "explanation", "factual", "off-topic"])
    max_steps = st.slider("Step budget", 3, 12, pc.CConfig().agent_max_steps, key="c_agent_steps",
                          help="Lower it to watch the agent stop early and still answer.")
    if text and st.button("Run the agent", type="primary", key="c_agent_go"):
        try:
            answerer, llm, nli, notes = core.get_answerer(team, S)
            for n in notes:
                st.warning(n)
            cfg = dataclasses.replace(answerer.cfg, agent_max_steps=max_steps)
            agent = pc.VideoAgent(answerer, read_window=team.ns["transcript_text_at"], config=cfg)
            with st.spinner("The agent is working ..."):
                ans = agent.run(text, video_id=video_id)
            st.session_state["c_agent_answer"] = ans
        except Exception as e:
            st.error("The agent failed.")
            st.exception(e)
    ans = st.session_state.get("c_agent_answer")
    if ans:
        st.subheader(ans["question"])
        core.show_answer_card(team, ans, prefix="c_agent")
        with st.expander("Trace as text"):
            st.code("\n".join(pc._trace_line(s) for s in ans.get("trace", [])), language=None)
    core.player_panel()


# ---------------------------------------------------------------------------------------------
def metrics_tab(team, S):
    st.markdown("**Answer metrics** on the same questions for three systems: plain RAG (no reranking), RAG with reranking and "
                "pictures, and the agent. *evidence_hit* is a retrieval property (did the moments given to the model contain the "
                "true range), *citation_hit / precision* are about the cited moments, *faithfulness* comes from the NLI check, "
                "ROUGE-L and BERTScore compare with the reference answers, and the abstention numbers show whether it refuses "
                "exactly when it should.")
    c1, c2, c3 = st.columns(3)
    split = c1.radio("Questions", ["test", "dev"], horizontal=True, key="c_m_split",
                     help="Use test only for the final numbers (once).")
    names = c2.multiselect("Systems", ["Plain RAG (no rerank)", "RAG + rerank", "Agent"],
                           default=["Plain RAG (no rerank)", "RAG + rerank", "Agent"], key="c_m_systems")
    bert = c3.checkbox("Also compute BERTScore (downloads distilbert)", value=False, key="c_m_bert")
    if not S["use_nli"]:
        st.info("The grounding check is off, so faithfulness and grounded_rate stay empty. "
                "Tick 'Check that every sentence is supported' in the sidebar to fill them in.")
    qs = [q for q in team.questions if q["split"] == split]
    limit = st.slider("Number of questions", 1, max(1, len(qs)), len(qs), key="c_m_n",
                      help="The full set is used for the report; a smaller number is quicker for a trial.")
    qs = qs[:limit]
    st.caption(f"{len(qs)} {split} questions ({sum(q['qtype'] != 'off-topic' for q in qs)} answerable, "
               f"{sum(q['qtype'] == 'off-topic' for q in qs)} off-topic).")
    out_sum, out_q = core.OUTPUTS / f"c4_answer_metrics_{split}.csv", core.OUTPUTS / f"c4_per_question_{split}.csv"

    if st.button("Run the answer evaluation", type="primary", disabled=not names or not qs, key="c_m_go"):
        try:
            answerer, llm, nli, notes = core.get_answerer(team, S)
            for n in notes:
                st.warning(n)
            cfg, link = answerer.cfg, team.ns["video_link"]
            plain = pc.RAGAnswerer(team.searcher_plain, llm, nli, None, cfg, link_fn=link)
            agent = pc.VideoAgent(answerer, read_window=team.ns["transcript_text_at"], config=cfg)
            systems = {"Plain RAG (no rerank)": lambda q: plain.ask(q["question"], q["video_id"], use_visual=False),
                       "RAG + rerank": lambda q: answerer.ask(q["question"], q["video_id"]),
                       "Agent": lambda q: agent.run(q["question"], q["video_id"])}
            summary, rows_all, records = [], [], []
            bar = st.progress(0.0, text="Starting ...")
            for i, name in enumerate(names):
                bar.progress(i / len(names), text=f"Running: {name}")
                rows, recs = pc.run_system(name, systems[name], qs, is_hit=team.ns["is_hit"], llm=llm,
                                           verbose=False, compute_bertscore=bert)
                rows_all += rows
                records += recs
                summary.append({"system": name, **pc.summarize_scores(rows)})
            bar.progress(1.0, text="Done")
            sdf = pd.DataFrame(summary).set_index("system")
            core.OUTPUTS.mkdir(parents=True, exist_ok=True)
            sdf.to_csv(out_sum)
            pd.DataFrame(rows_all).to_csv(out_q, index=False)
            (core.OUTPUTS / f"c4_answers_{split}.json").write_text(
                __import__("json").dumps(pc.records_to_jsonable(records), indent=2), encoding="utf-8")
            st.session_state["c_m_real"] = answerer.engine_is_real
        except ImportError as e:
            st.error(f"A package for the metrics is missing: {e}. Install it with `pip install rouge-score bert-score`.")
        except Exception as e:
            st.error("The evaluation failed.")
            st.exception(e)

    if not out_sum.exists():
        st.info("Nothing to show yet. Press the button.")
        return
    if st.session_state.get("c_m_real") is False:
        st.warning("These numbers were produced with the extractive demo engine. They show that the pipeline runs, not how good the answers are.")
    sdf = pd.read_csv(out_sum).set_index("system")
    st.dataframe(sdf[[c for c in METRIC_COLS if c in sdf.columns]].round(3))
    plot_cols = [c for c in ["citation_hit", "faithfulness", "rougeL", "bertscore_f1", "abstention_acc"] if c in sdf.columns]
    if plot_cols:
        st.bar_chart(sdf[plot_cols])
    if out_q.exists():
        per_q = pd.read_csv(out_q)
        st.markdown("**By question type**")
        agg = per_q.groupby(["system", "qtype"]).agg(n=("qid", "count"), abstained=("abstained", "mean"),
                                                     citation_hit=("citation_hit", "mean"),
                                                     faithfulness=("faithfulness", "mean"), rougeL=("rougeL", "mean")).round(2)
        st.dataframe(agg)
        st.markdown("**Where do the errors come from?**")
        ans_rows = per_q[per_q["answerable"].astype(bool)]
        err = []
        for name, g in ans_rows.groupby("system"):
            hit = g["evidence_hit"].astype(bool)
            cit = g["citation_hit"].fillna(False).astype(bool)
            err.append({"system": name, "answerable": len(g), "retrieval errors": int((~hit).sum()),
                        "generation errors": int((hit & ~cit).sum())})
        st.dataframe(pd.DataFrame(err), hide_index=True)
        with st.expander("Per question"):
            st.dataframe(per_q.drop(columns=[c for c in ["prediction", "reference"] if c in per_q.columns]), hide_index=True)
        st.download_button("Download the summary (CSV)", sdf.to_csv().encode("utf-8"), file_name=out_sum.name)


# ---------------------------------------------------------------------------------------------
def tests_tab():
    st.markdown("**Unit tests.** Person C's tests use small fakes (a fake searcher, a scripted LLM, a word-overlap grounder) so they "
                "run in seconds. The integration test runs Person C's code on the real Person A data and Person B search code, with only "
                "the language model and the NLI model replaced.")
    files = sorted(p.name for p in TESTS_DIR.glob("test_*.py"))
    pick = st.multiselect("Test files", files, default=[f for f in files if f == "test_person_c.py"], key="c_tests_files")
    if st.button("Run the tests", key="c_tests_go", disabled=not pick):
        with st.spinner("Running pytest ..."):
            try:
                res = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", *[str(TESTS_DIR / f) for f in pick]],
                                     capture_output=True, text=True, timeout=900, cwd=str(core.APP_DIR))
                (st.success if res.returncode == 0 else st.error)("All tests passed" if res.returncode == 0 else "Some tests failed")
                st.code((res.stdout + res.stderr)[-6000:], language=None)
            except subprocess.TimeoutExpired:
                st.error("The tests took longer than 15 minutes and were stopped.")
