"""
Person C: grounded answers, timestamp citations, NLI grounding check, agent, answer metrics.

How this file connects to the rest of the project
-------------------------------------------------
Person A builds the transcripts, chunks and embeddings. Person B turns a question into
*moments* with ``searcher.find_moments(question, video_id=None, k=3)``. Every moment is a dict:

    {"video_id", "title", "start", "end", "text", "score", "chunk_ids", "confidence", "no_match"}

and ``VisualMomentSearcher`` adds ``"frames": [{"time", "caption", "frame_path", "score"}, ...]``.

This module never searches by itself. It receives B's searcher objects (and A's
``transcript_text_at``) as arguments, so the same code works in the merged team notebook and in
the unit tests (where fake objects are passed in). Nothing here changes A's or B's code.

Sections
--------
C0  configuration and small helpers
C1  LLM backend + prompt + generate_answer()                 (team plan task C1)
C2  citation parsing, timestamp mapping, NLI grounding, ask() (team plan task C2)
C3  the agent: plan -> tools -> evaluate evidence -> retry -> answer -> verify (task C3, bonus)
C4  answer metrics: citation accuracy, faithfulness, ROUGE-L, BERTScore, abstention (task C4)

Heavy libraries (torch, transformers, sentence-transformers, rouge-score, bert-score) are only
imported inside the functions that need them, so ``import person_c`` is instant.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

# =============================================================================================
# C0. Configuration and small helpers
# =============================================================================================

NOT_FOUND_TEXT = "I could not find the answer in the video."


@dataclass
class CConfig:
    """Every setting Person C can tune. Saved to person_c_outputs/config_c.json by the notebook."""
    llm_name: str = "Qwen/Qwen2.5-1.5B-Instruct"   # open-source instruct LLM (team plan choice)
    load_in_4bit: bool = False                      # only needed on very small GPUs
    temperature: float = 0.0                        # 0 = greedy decoding (deterministic)
    max_new_tokens: int = 200
    prompt_version: str = "v2"                      # "v1" (short) or "v2" (strict rules); chosen on dev
    nli_name: str = "cross-encoder/nli-deberta-v3-small"
    entail_threshold: float = 0.5                   # sentence is "supported" if P(entailment) >= this
    max_moments: int = 5                            # evidence passed to the LLM
    max_evidence_chars: int = 1500                  # per moment, keeps the prompt small for a 1.5B model
    top_k: int = 3                                  # moments asked from B's searcher per search
    low_confidence: float = 0.05                    # top moment confidence below this -> warning
    strong_confidence: float = 0.5                  # agent: evidence is "strong" at/above this
    agent_max_steps: int = 10                       # hard budget: tool calls + LLM calls
    agent_max_retries: int = 2                      # re-searches per sub-question
    agent_max_verify: int = 1                       # regenerations after a failed grounding check
    seed: int = 42

    def to_dict(self):
        return asdict(self)


class LLMError(RuntimeError):
    """Raised when the language model fails (out of memory, download error, ...)."""


def format_timestamp(seconds) -> str:
    """340.5 -> '5:40', 3725 -> '1:02:05' (labels are always made in code, never by the LLM)."""
    s = max(0, int(seconds))
    h, rest = divmod(s, 3600)
    m, sec = divmod(rest, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def default_link(video_id: str, seconds) -> Optional[str]:
    """YouTube jump link when the id is a real YouTube id, otherwise None."""
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", str(video_id)):
        return f"https://youtu.be/{video_id}?t={int(seconds)}"
    return None


def _shorten(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    return cut[: cut.rfind(" ")] + " ..." if " " in cut else cut + " ..."


def _dedupe(items):
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# =============================================================================================
# C1. LLM backend, prompt and generate_answer()
# =============================================================================================

class QwenLLM:
    """Small open-source chat model run locally with Hugging Face transformers.

    chat(messages) takes OpenAI-style messages [{"role": "system"|"user", "content": str}] and
    returns the generated text. Any failure becomes an LLMError so callers can recover.
    """

    def __init__(self, name: str = CConfig.llm_name, device: Optional[str] = None,
                 load_in_4bit: bool = False, seed: int = 42):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name, self.seed = name, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs = {}
        if self.device == "cuda" and load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                                                               bnb_4bit_compute_dtype=torch.float16)
            kwargs["device_map"] = "auto"
        else:
            import transformers
            major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
            key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"     # renamed in transformers 4.56
            # GPU: float16. CPU: bfloat16 halves the memory (1.5B params = 3 GB instead of 6 GB)
            kwargs[key] = torch.float16 if self.device == "cuda" else torch.bfloat16
        print(f"Loading {name} on {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
        if "device_map" not in kwargs:
            self.model.to(self.device)
        self.model.eval()
        self.calls, self.seconds = 0, 0.0

    def chat(self, messages, temperature: float = 0.0, max_new_tokens: int = 200) -> str:
        import torch
        t0 = time.perf_counter()
        try:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            gen = {"max_new_tokens": max_new_tokens, "pad_token_id": self.tokenizer.eos_token_id}
            if temperature and temperature > 0:
                torch.manual_seed(self.seed)
                gen.update(do_sample=True, temperature=float(temperature), top_p=0.9)
            else:   # greedy: switch off the sampling defaults stored in Qwen's generation_config
                gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            with torch.no_grad():
                out = self.model.generate(**inputs, **gen)
            text = self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        except Exception as e:                                   # OOM, CUDA errors, ...
            raise LLMError(f"{type(e).__name__}: {e}") from e
        finally:
            self.calls += 1
            self.seconds += time.perf_counter() - t0
        return text.strip()


class FakeLLM:
    """Stand-in LLM for tests and demos without a GPU.

    responses: list of strings returned in order (the last one repeats), or
    fn: function(messages) -> str, or fail=True to simulate an API/model failure.
    """

    def __init__(self, responses=None, fn: Optional[Callable] = None, fail: bool = False):
        self.responses = list(responses or [])
        self.fn, self.fail = fn, fail
        self.calls = []

    def chat(self, messages, temperature: float = 0.0, max_new_tokens: int = 200) -> str:
        self.calls.append({"messages": messages, "temperature": temperature})
        if self.fail:
            raise LLMError("simulated LLM failure")
        if self.fn is not None:
            return self.fn(messages)
        if not self.responses:
            return NOT_FOUND_TEXT
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def extractive_fake_llm():
    """Dry-run stand-in for the LLM (no download, no GPU): copies the first sentence of evidence [1].
    Used only to check that every piece of the pipeline is wired correctly; its answers are NOT results."""
    def fn(messages):
        system, user = messages[0]["content"], messages[-1]["content"]
        if system.startswith("You are the planner"):
            return "(dry run: no JSON)"                    # forces the rule-based router
        if system.startswith("Rewrite"):
            return user.rstrip("?") + " explained"
        if system.startswith("Summarize"):
            return split_sentences(user)[0] if split_sentences(user) else user[:200]
        m = re.search(r"\[1\] From .*?\nTranscript: (.*)", user)
        if not m:
            return NOT_FOUND_TEXT
        first = split_sentences(m.group(1))
        return (first[0] if first else m.group(1)[:200]).rstrip(".") + " [1]."
    return FakeLLM(fn=fn)


PROMPTS = {
    # v1: short and simple
    "v1": ("You answer questions about a video using only the numbered evidence from its transcript. "
           "Answer in 2 to 3 sentences and cite the evidence with [1], [2]. "
           f"If the evidence does not contain the answer, reply exactly: {NOT_FOUND_TEXT}"),
    # v2: explicit rules (grounding, citations, no times, refusal)
    "v2": ("You answer questions about a video. You may only use the numbered evidence below "
           "(transcript excerpts and, if present, short automatic descriptions of what is on screen).\n"
           "Rules:\n"
           "1. Use only facts written in the evidence. Do not add outside knowledge.\n"
           "2. Answer in 1 to 3 short sentences.\n"
           "3. End every sentence with the number of the evidence that supports it, like [1] or [2].\n"
           "4. Never write times or timestamps.\n"
           f"5. If the evidence does not answer the question, reply exactly: {NOT_FOUND_TEXT}"),
}


def format_evidence(moments, max_chars: int = 1500) -> str:
    """Numbered evidence block. Times are left out on purpose, so the model cannot copy them."""
    blocks = []
    for i, m in enumerate(moments, 1):
        text = m.get("prompt_text") or m.get("text", "")
        lines = [f"[{i}] From \"{m.get('title') or m.get('video_id')}\"",
                 f"Transcript: {_shorten(text, max_chars)}"]
        captions = _dedupe([f.get("caption", "") for f in m.get("frames") or [] if f.get("caption")])
        if captions:
            lines.append("On screen (automatic description): " + "; ".join(captions[:3]))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_messages(question: str, moments, prompt_version: str = "v2", max_chars: int = 1500,
                   instruction: str = ""):
    if prompt_version not in PROMPTS:
        raise ValueError(f"unknown prompt version {prompt_version!r}; use one of {list(PROMPTS)}")
    user = f"Evidence:\n{format_evidence(moments, max_chars)}\n\nQuestion: {question.strip()}\n"
    if instruction:
        user += f"{instruction.strip()}\n"
    user += "Answer:"
    return [{"role": "system", "content": PROMPTS[prompt_version]}, {"role": "user", "content": user}]


TIME_RE = re.compile(r"\(?\b(?:at\s+)?\d{1,2}:\d{2}(?::\d{2})?\b\)?")


def generate_answer(question: str, moments, llm, config: Optional[CConfig] = None,
                    prompt_version: Optional[str] = None, temperature: Optional[float] = None,
                    instruction: str = "") -> str:
    """C1 output: answer text with [n] citation markers (raises LLMError if the model fails)."""
    cfg = config or CConfig()
    messages = build_messages(question, moments, prompt_version or cfg.prompt_version,
                              cfg.max_evidence_chars, instruction)
    text = llm.chat(messages, temperature=cfg.temperature if temperature is None else temperature,
                    max_new_tokens=cfg.max_new_tokens)
    text = TIME_RE.sub("", text)                 # safety net: the model must never write times
    return re.sub(r"[ \t]+", " ", text).strip()


def is_refusal(text: str) -> bool:
    t = (text or "").lower()
    return (not t.strip()) or "could not find the answer" in t or "couldn't find the answer" in t \
        or "does not contain the answer" in t or "not mentioned in the" in t


# =============================================================================================
# C2. Citations, timestamps, grounding check and ask()
# =============================================================================================

CITE_RE = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")


def normalize_citations(text: str, n_moments: int):
    """'[1, 2]' -> '[1][2]', invalid numbers such as [7] (only 3 moments) are removed.
    Returns (clean_text, invalid_numbers)."""
    invalid = []

    def repl(match):
        nums = [int(x) for x in re.split(r"[,;]", match.group(1)) if x.strip()]
        ok = [n for n in nums if 1 <= n <= n_moments]
        invalid.extend(n for n in nums if not 1 <= n <= n_moments)
        return "".join(f"[{n}]" for n in _dedupe(ok))

    text = CITE_RE.sub(repl, text or "")
    text = re.sub(r"([.!?])\s*((?:\[\d+\])+)", r" \2\1", text)    # "fact. [1]" -> "fact [1]."
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip(), invalid


def citations_in(text: str):
    return [int(n) for n in re.findall(r"\[(\d+)\]", text or "")]


def strip_citations(text: str) -> str:
    return re.sub(r"\s{2,}", " ", CITE_RE.sub("", text or "")).replace(" .", ".").strip()


def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def make_source(n: int, moment, format_time=format_timestamp, link_fn=None, auto: bool = False):
    link_fn = link_fn or default_link
    try:
        link = link_fn(moment["video_id"], moment["start"])
    except Exception:
        link = None
    return {"n": n, "video_id": moment["video_id"], "title": moment.get("title", moment["video_id"]),
            "start": float(moment["start"]), "end": float(moment["end"]),
            "label": format_time(moment["start"]), "link": link, "auto": auto}


def map_sources(text: str, moments, format_time=format_timestamp, link_fn=None):
    """[n] -> source dicts, in order of first use, without duplicate moments. Times come from code."""
    sources, seen = [], set()
    for n in citations_in(text):
        m = moments[n - 1]
        key = (m["video_id"], round(float(m["start"]), 2))
        if key not in seen:
            seen.add(key)
            sources.append(make_source(n, m, format_time, link_fn))
    return sources


class NLIGrounder:
    """Natural Language Inference cross-encoder: P(premise entails hypothesis)."""

    def __init__(self, name: str = CConfig.nli_name, device: Optional[str] = None):
        from sentence_transformers import CrossEncoder
        print(f"Loading NLI model {name} ...")
        self.model = CrossEncoder(name, device=device)
        labels = {int(i): str(l).lower() for i, l in self.model.model.config.id2label.items()}
        self.entail_idx = next(i for i, l in labels.items() if l.startswith("entail"))
        self.labels = labels

    def entailment(self, pairs):
        if not pairs:
            return []
        probs = self.model.predict(pairs, apply_softmax=True, show_progress_bar=False, batch_size=16)
        return [float(p[self.entail_idx]) for p in probs]


class FakeGrounder:
    """Test stand-in: share of the hypothesis' content words that appear in the premise."""
    STOP = {"the", "a", "an", "of", "to", "and", "is", "are", "in", "on", "it", "that", "this", "for",
            "with", "as", "by", "was", "be", "what", "which", "video", "speaker", "says"}

    def __init__(self, fn: Optional[Callable] = None):
        self.fn = fn
        self.calls = 0

    def entailment(self, pairs):
        self.calls += 1
        if self.fn:
            return [float(self.fn(p, h)) for p, h in pairs]
        out = []
        for premise, hyp in pairs:
            words = {w for w in re.findall(r"[a-z0-9]+", hyp.lower()) if w not in self.STOP}
            prem = set(re.findall(r"[a-z0-9]+", premise.lower()))
            out.append(len(words & prem) / len(words) if words else 0.0)
        return out


def premise_windows(moment, max_sentences: int = 3):
    """Short premises for NLI: NLI models are trained on short premises, so a long moment is cut into
    overlapping windows of a few sentences (the best window counts). Frame captions are added too."""
    sents = split_sentences(moment.get("text", "")) or [moment.get("text", "")]
    wins = [" ".join(sents[i:i + max_sentences]) for i in range(0, max(1, len(sents) - max_sentences + 1), 2)]
    if len(sents) > max_sentences and (len(sents) - max_sentences) % 2:
        wins.append(" ".join(sents[-max_sentences:]))
    for f in moment.get("frames") or []:
        if f.get("caption"):
            wins.append(f"The video shows {f['caption']}.")
    return [w for w in wins if w.strip()]


def check_grounding(answer_text: str, moments, grounder, threshold: float = 0.5):
    """Each answer sentence is tested against the moments it cites (or all moments if it cites none).
    Returns {"grounded", "faithfulness", "sentences": [...]}; unsupported sentences are flagged."""
    sentences, pairs, owners = [], [], []
    for si, sent in enumerate(split_sentences(answer_text)):
        hyp = strip_citations(sent)
        cited = [n for n in citations_in(sent) if 1 <= n <= len(moments)]
        sentences.append({"sentence": sent, "cited": cited, "entailment": None, "supported": None,
                          "best_moment": None})
        if len(re.findall(r"[A-Za-z0-9]+", hyp)) < 3:          # "Yes." or a lone marker: nothing to check
            continue
        for n in (cited or range(1, len(moments) + 1)):
            for prem in premise_windows(moments[n - 1]):
                pairs.append((prem, hyp))
                owners.append((si, n))
    probs = grounder.entailment(pairs) if pairs else []
    for (si, n), p in zip(owners, probs):
        s = sentences[si]
        if s["entailment"] is None or p > s["entailment"]:
            s["entailment"], s["best_moment"] = p, n
    checked = [s for s in sentences if s["entailment"] is not None]
    for s in checked:
        s["supported"] = s["entailment"] >= threshold
    n_ok = sum(s["supported"] for s in checked)
    return {"grounded": bool(checked) and n_ok == len(checked),
            "faithfulness": (n_ok / len(checked)) if checked else None,
            "n_checked": len(checked), "sentences": sentences}


VISUAL_CUES = re.compile(
    r"\b(shown|shows?|showing|on (the )?screen|slides?|pictures?|images?|diagrams?|charts?|graphs?|"
    r"displayed|visible|look(s)? like|written|logos?|wearing|colou?rs?|title card|appears? on)\b", re.I)


def needs_visual(question: str) -> bool:
    """Rule: questions about what is SHOWN go to B's VisualMomentSearcher (text + CLIP frames)."""
    return bool(VISUAL_CUES.search(question or ""))


class RAGAnswerer:
    """Plain RAG answer generation on top of Person B's searchers.

    searcher   : B's MomentSearcher (text) - required
    vsearcher  : B's VisualMomentSearcher (text + frames) - optional
    llm        : QwenLLM or FakeLLM
    grounder   : NLIGrounder / FakeGrounder, or None to skip the grounding check
    """

    def __init__(self, searcher, llm, grounder=None, vsearcher=None, config: Optional[CConfig] = None,
                 format_time: Callable = format_timestamp, link_fn: Optional[Callable] = None):
        self.searcher, self.vsearcher, self.llm, self.grounder = searcher, vsearcher, llm, grounder
        self.cfg = config or CConfig()
        self.format_time, self.link_fn = format_time, link_fn

    # ---- retrieval (Person B) ----
    def search(self, question: str, video_id=None, use_visual="auto", k=None):
        want_visual = use_visual is True or (use_visual == "auto" and needs_visual(question))
        mode = "text+visual" if (want_visual and self.vsearcher is not None) else "text"
        searcher = self.vsearcher if mode == "text+visual" else self.searcher
        return searcher.find_moments(question, video_id=video_id, k=k or self.cfg.top_k), mode

    # ---- answer from given moments (used by ask() and by the agent) ----
    def answer_from_moments(self, question: str, moments, prompt_version=None, temperature=None,
                            instruction: str = "", search_mode: str = "given"):
        t0 = time.perf_counter()
        base = {"question": question, "search_mode": search_mode, "raw_llm": None, "grounding": None,
                "warnings": [], "moments": list(moments or [])}
        if not moments:
            return self._finish(base, NOT_FOUND_TEXT, [], "not_found", True, t0,
                                reason="retrieval returned no moments")
        usable = [m for m in moments if not m.get("no_match")]
        if not usable:      # B's no-match flag: the LLM is never called, so it cannot invent an answer
            return self._finish(base, NOT_FOUND_TEXT, [], "not_found", True, t0,
                                reason="best moment is below Person B's no-match threshold")
        usable = usable[: self.cfg.max_moments]
        base["moments"] = usable
        try:
            raw = generate_answer(question, usable, self.llm, self.cfg, prompt_version, temperature, instruction)
        except LLMError as e:
            # recovery: still give the user the retrieved timestamps
            sources = [make_source(i, m, self.format_time, self.link_fn) for i, m in enumerate(usable, 1)]
            listing = "; ".join(f"{s['title']} at {s['label']}" for s in sources)
            base["warnings"].append(f"LLM failed: {e}")
            return self._finish(base, f"The answer could not be generated. The most relevant moments are: "
                                      f"{listing}.", sources, "llm_error", False, t0)
        base["raw_llm"] = raw
        if is_refusal(raw):
            return self._finish(base, NOT_FOUND_TEXT, [], "not_found", True, t0,
                                reason="the LLM said the evidence does not answer the question")
        text, invalid = normalize_citations(raw, len(usable))
        if invalid:
            base["warnings"].append(f"dropped invalid citation numbers {sorted(set(invalid))}")
        sources = map_sources(text, usable, self.format_time, self.link_fn)
        grounded = None
        if self.grounder is not None:
            g = check_grounding(text, usable, self.grounder, self.cfg.entail_threshold)
            base["grounding"], grounded = g, g["grounded"]
            used = {s["n"] for s in sources}
            for s in g["sentences"]:        # uncited but supported sentence: cite the moment NLI found
                if not s["cited"] and s["supported"] and s["best_moment"] not in used:
                    sources.append(make_source(s["best_moment"], usable[s["best_moment"] - 1],
                                               self.format_time, self.link_fn, auto=True))
                    used.add(s["best_moment"])
            bad = [s["sentence"] for s in g["sentences"] if s["supported"] is False]
            if bad:
                base["warnings"].append(f"{len(bad)} sentence(s) not supported by the cited evidence")
        if not citations_in(text):
            base["warnings"].append("the model did not cite any evidence")
        status = "answered" if grounded is not False else "partially_grounded"
        confs = [m["confidence"] for m in usable if m.get("confidence") is not None]
        if confs and max(confs) < self.cfg.low_confidence:
            base["warnings"].append(f"low retrieval confidence ({max(confs):.2f})")
        return self._finish(base, text, sources, status, grounded, t0)

    def ask(self, question: str, video_id=None, use_visual="auto", prompt_version=None, temperature=None):
        """Team-plan signature ask(question, video_id) -> Answer
        {"answer", "grounded", "sources": [{"video_id", "start", "label", ...}], "status", ...}"""
        t0 = time.perf_counter()
        moments, mode = self.search(question, video_id, use_visual)
        t_search = time.perf_counter() - t0
        ans = self.answer_from_moments(question, moments, prompt_version, temperature, search_mode=mode)
        ans["timing"]["search_s"] = round(t_search, 3)
        return ans

    @staticmethod
    def _finish(base, text, sources, status, grounded, t0, reason=None):
        base.update(answer=text, sources=sources, status=status, grounded=grounded,
                    timing={"answer_s": round(time.perf_counter() - t0, 3)})
        if reason:
            base["reason"] = reason
        return base


def show_answer(ans, show_evidence: bool = False):
    print(f"Q: {ans['question']}")
    print(f"A: {ans['answer']}")
    flag = {True: "yes", False: "NO", None: "not checked"}[ans.get("grounded")]
    print(f"   status: {ans['status']} | grounded: {flag} | search: {ans.get('search_mode')}")
    if ans.get("reason"):
        print(f"   reason: {ans['reason']}")
    for s in ans.get("sources", []):
        auto = " (added by the NLI check)" if s.get("auto") else ""
        print(f"   [{s['n']}] {s['title']} at {s['label']}{auto}" + (f"  {s['link']}" if s.get("link") else ""))
    g = ans.get("grounding")
    if g:
        for s in g["sentences"]:
            if s["entailment"] is not None:
                mark = "ok " if s["supported"] else "!! "
                print(f"   {mark}P(entail)={s['entailment']:.2f}  {s['sentence'][:110]}")
    for w in ans.get("warnings", []):
        print(f"   warning: {w}")
    if show_evidence:
        for i, m in enumerate(ans.get("moments", []), 1):
            conf = f"{m['confidence']:.2f}" if m.get("confidence") is not None else "n/a"
            print(f"   evidence [{i}] {format_timestamp(m['start'])}-{format_timestamp(m['end'])} "
                  f"conf {conf}: {m.get('text', '')[:120]}...")


# =============================================================================================
# C3. The agent
# =============================================================================================

PLAN_TYPES = ("simple", "multi-part", "summary", "visual", "off-topic")

PLANNER_PROMPT = (
    "You are the planner of a question-answering agent for videos. Read the user's question and "
    "output ONLY a JSON object, nothing else, with these keys:\n"
    '  "type": one of "simple", "multi-part", "summary", "visual", "off-topic"\n'
    '  "sub_questions": list of self-contained questions to search for (one for simple questions, '
    "two to four for multi-part questions; repeat names instead of pronouns)\n"
    '  "needs_visual": true if the question is about what is shown on screen\n'
    "Types: simple = asks one thing; multi-part = asks several things; summary = asks for an overview "
    "of a part of the video; visual = about images, slides or text on screen; off-topic = clearly "
    "unrelated to any video content.")

REWRITE_PROMPT = ("Rewrite the question as a short search query (at most 12 words) that uses different "
                  "words with the same meaning. Output only the query.")

SUMMARY_PROMPT = ("Summarize this part of a video transcript in 3 short sentences. Use only the text.")

_STOP = set("""a an the of to and or in on at for with by from is are was were be been do does did what which who
whom whose when where why how this that these those it its he she they them his her their there here
about into than then so such can could would should will may might must speaker video talk say says said
tell me please according does mention mentioned approximately""".split())


def keywords(text: str, limit: int = 10) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9']+", text or "") if w.lower() not in _STOP and len(w) > 1]
    return " ".join(_dedupe(words)[:limit])


def split_multi_part(question: str):
    """Rule-based split: '..., and what ...' / '..., how ...' / '? What ...' become sub-questions."""
    q = question.strip()
    parts = re.split(r"\?\s+(?=[A-Z])|,\s*and\s+(?=\w)|;\s*|"
                     r",\s+(?=(?:how|what|why|who|when|where|which)\b)|"
                     r"\s+and\s+(?=(?:what|how|why|who|when|where|which|does|did)\b)", q, flags=re.I)
    parts = [p.strip(" ,?") for p in parts if p and len(p.split()) >= 3]
    return [p[0].upper() + p[1:] + "?" for p in parts] if len(parts) >= 2 else [q]


class VideoAgent:
    """Bounded agent: plan -> choose tools -> search -> evaluate evidence -> retry/recover ->
    answer -> verify with NLI -> repair. Every step is logged in a trace.

    Tools wrap the teammates' functions:
      search_transcript -> Person B  MomentSearcher.find_moments        (hybrid + rerank + moments)
      search_visual     -> Person B  VisualMomentSearcher.find_moments  (adds CLIP frames)
      read_window       -> Person A  transcript_text_at(video_id, start, end, pad)
      summarize_window  -> LLM summary of read_window (compresses long windows for the small LLM)
    """

    def __init__(self, answerer: RAGAnswerer, read_window: Optional[Callable] = None,
                 config: Optional[CConfig] = None, verbose: bool = False):
        self.ans = answerer
        self.cfg = config or answerer.cfg
        self.read_window_fn = read_window
        self.verbose = verbose
        self.tools = {
            "search_transcript": {"fn": self._t_search_transcript,
                                  "description": "hybrid BM25+dense search with reranking (Person B)"},
            "search_visual": {"fn": self._t_search_visual,
                              "description": "same search plus CLIP similarity of key frames (Person B)"},
            "read_window": {"fn": self._t_read_window,
                            "description": "exact transcript text between two times (Person A)"},
            "summarize_window": {"fn": self._t_summarize_window,
                                 "description": "LLM summary of a transcript window"},
        }

    # ---------------- tools ----------------
    def _t_search_transcript(self, query, video_id=None):
        return self.ans.searcher.find_moments(query, video_id=video_id, k=self.cfg.top_k)

    def _t_search_visual(self, query, video_id=None):
        if self.ans.vsearcher is None:
            raise RuntimeError("no visual searcher available")
        return self.ans.vsearcher.find_moments(query, video_id=video_id, k=self.cfg.top_k)

    def _t_read_window(self, video_id, start, end):
        if self.read_window_fn is None:
            raise RuntimeError("no read_window function available")
        return self.read_window_fn(video_id, start, end, pad=0)

    def _t_summarize_window(self, video_id, start, end):
        text = self._t_read_window(video_id, start, end)
        return self.ans.llm.chat([{"role": "system", "content": SUMMARY_PROMPT},
                                  {"role": "user", "content": _shorten(text, 4000)}],
                                 temperature=0.0, max_new_tokens=160)

    # ---------------- bookkeeping ----------------
    def _log(self, kind, detail, **extra):
        step = {"step": len(self.trace) + 1, "kind": kind, "detail": detail, **extra}
        self.trace.append(step)
        if self.verbose:
            print(_trace_line(step))

    def _budget_left(self, reserve: int = 0) -> bool:
        return self.steps_used + reserve < self.cfg.agent_max_steps

    def _call(self, tool, **args):
        """Run one tool inside the budget; errors are logged and turned into None (no crash)."""
        if not self._budget_left(reserve=1):          # one step is always kept for the final answer
            self.stopped_reason = "step_limit"
            self._log("stop", f"step budget reached ({self.cfg.agent_max_steps}); not calling {tool}")
            return None
        self.steps_used += 1
        t0 = time.perf_counter()
        try:
            result = self.tools[tool]["fn"](**args)
            self._log("tool", f"{tool}", tool=tool, args=args, result=_summarize_result(result),
                      ms=round(1000 * (time.perf_counter() - t0)))
            return result
        except Exception as e:
            self._log("error", f"{tool} failed: {type(e).__name__}: {e}", tool=tool, args=args)
            return None

    def _llm(self, messages, max_new_tokens=120, purpose="llm"):
        if not self._budget_left(reserve=1):
            self.stopped_reason = "step_limit"
            return None
        self.steps_used += 1
        try:
            return self.ans.llm.chat(messages, temperature=0.0, max_new_tokens=max_new_tokens)
        except LLMError as e:
            self._log("error", f"{purpose}: LLM failed ({e})")
            return None

    # ---------------- planning ----------------
    def rule_plan(self, question):
        q = question.strip()
        if re.match(r"^(summari[sz]e|give (me )?(a |an )?(short )?(summary|overview)|what is (this|the) "
                    r"(video|talk|episode|podcast|section|part) about)", q, re.I):
            return {"type": "summary", "sub_questions": [q], "needs_visual": False}
        subs = split_multi_part(q)
        vis = needs_visual(q)
        if len(subs) > 1:
            return {"type": "multi-part", "sub_questions": subs, "needs_visual": vis}
        return {"type": "visual" if vis else "simple", "sub_questions": [q], "needs_visual": vis}

    def _parse_plan(self, raw, question):
        m = re.search(r"\{.*\}", raw or "", re.S)
        if not m:
            raise ValueError("no JSON object in the planner output")
        plan = json.loads(m.group(0))
        if plan.get("type") not in PLAN_TYPES:
            raise ValueError(f"unknown type {plan.get('type')!r}")
        subs = [s.strip() for s in plan.get("sub_questions") or [] if isinstance(s, str) and len(s.split()) >= 3]
        if plan["type"] == "multi-part" and len(subs) < 2:
            raise ValueError("multi-part plan with fewer than two sub-questions")
        if plan["type"] != "multi-part" or not subs:
            subs = [question]
        return {"type": plan["type"], "sub_questions": subs[:4],
                "needs_visual": bool(plan.get("needs_visual")) or plan["type"] == "visual"}

    def plan(self, question):
        raw = self._llm([{"role": "system", "content": PLANNER_PROMPT},
                         {"role": "user", "content": f"Question: {question}"}], 200, "planner")
        try:
            p = self._parse_plan(raw, question)
            src = "llm"
        except Exception as e:
            p, src = self.rule_plan(question), "rules"
            self._log("decision", f"planner output unusable ({e if raw else 'no output'}); "
                                  f"using the rule-based router", raw=raw)
        # the rule router also catches multi-part questions the small LLM labelled as simple
        rule = self.rule_plan(question)
        if src == "llm" and p["type"] == "simple" and rule["type"] == "multi-part":
            p, src = rule, "llm+rules"
        if src.startswith("llm") and not p["needs_visual"] and rule["needs_visual"]:
            p["needs_visual"] = True
        return p, src

    # ---------------- evidence ----------------
    def evaluate(self, moments):
        """'none' (nothing usable), 'weak' (below strong_confidence), 'strong' or 'unscored'."""
        usable = [m for m in moments or [] if not m.get("no_match")]
        if not usable:
            return "none", None
        confs = [m["confidence"] for m in usable if m.get("confidence") is not None]
        if not confs:
            return "unscored", None
        top = max(confs)
        return ("strong" if top >= self.cfg.strong_confidence else "weak"), top

    def reformulate(self, sub_question, original, attempt, tried):
        cand = None
        if attempt == 1:
            raw = self._llm([{"role": "system", "content": REWRITE_PROMPT},
                             {"role": "user", "content": sub_question}], 40, "rewrite")
            if raw:
                cand = raw.strip().splitlines()[0].strip(" \"'")
        if not cand or cand.lower() in tried:
            cand = keywords(sub_question + " " + (original if original != sub_question else ""), 12)
        if cand.lower() in tried:
            cand = keywords(sub_question, 6)
        return cand

    def _gather(self, sub_q, question, plan, video_id):
        tool = "search_visual" if plan["needs_visual"] and self.ans.vsearcher is not None else "search_transcript"
        scope, query, tried, best, best_conf = video_id, sub_q, set(), [], -1.0
        max_retries = 0 if plan["type"] == "off-topic" else self.cfg.agent_max_retries
        verdict = "none"
        done = set()                                   # (tool, query, scope) already executed
        for attempt in range(max_retries + 1):
            if (tool, query.lower(), scope) in done:
                self._log("decision", "this search was already done; stop retrying")
                break
            done.add((tool, query.lower(), scope))
            tried.add(query.lower())
            moments = self._call(tool, query=query, video_id=scope)
            if moments is None and self.stopped_reason:
                break
            verdict, conf = self.evaluate(moments)
            conf_txt = f"{conf:.2f}" if conf is not None else "n/a"
            if (conf if conf is not None else 0.0) > best_conf or not best:
                usable = [m for m in moments or [] if not m.get("no_match")]
                if usable:
                    best, best_conf = usable, (conf if conf is not None else 0.0)
            if verdict in ("strong", "unscored"):
                self._log("decision", f"evidence is {verdict} (top confidence {conf_txt}); keep it")
                break
            if attempt == max_retries:
                self._log("decision", f"evidence is {verdict} (top confidence {conf_txt}); "
                                      f"retry limit ({max_retries}) reached")
                break
            # recovery decision for the next attempt
            if verdict == "none" and scope is not None and attempt == max_retries - 1:
                scope = None
                why = "nothing usable in this video: search all videos with the same query"
            elif tool == "search_transcript" and self.ans.vsearcher is not None and attempt == 0:
                tool = "search_visual"
                query = self.reformulate(sub_q, question, attempt + 1, tried)
                why = "add the visual list (frames) and rephrase the query"
            else:
                query = self.reformulate(sub_q, question, attempt + 1, tried)
                why = "rephrase the query"
            self._log("decision", f"evidence is {verdict} (top confidence {conf_txt}); retry: {why}",
                      next_query=query)
        # widen a weak moment with the exact transcript around it (answers often cross chunk borders)
        if best and verdict == "weak" and self.read_window_fn is not None and self._budget_left(reserve=1):
            m = dict(best[0])
            text = self._call("read_window", video_id=m["video_id"], start=max(0.0, m["start"] - 20),
                              end=m["end"] + 20)
            if text:
                m.update(text=text, start=max(0.0, m["start"] - 20), end=m["end"] + 20, expanded=True)
                best = [m] + best[1:]
        return best

    def run(self, question, video_id=None):
        """agent_ask(question) -> Answer dict with extra keys: plan, plan_source, trace, steps_used,
        stopped_reason."""
        self.trace, self.steps_used, self.stopped_reason = [], 0, None
        t0 = time.perf_counter()
        plan, src = self.plan(question)
        self._log("plan", f"type={plan['type']}, needs_visual={plan['needs_visual']}, "
                          f"{len(plan['sub_questions'])} sub-question(s) [{src}]",
                  plan=plan, source=src)

        evidence, per_sub = [], []
        for sq in plan["sub_questions"]:
            if self.stopped_reason:
                self._log("decision", f"skipping sub-question (budget exhausted): {sq}")
                per_sub.append([])
                continue
            got = self._gather(sq, question, plan, video_id)
            per_sub.append(got)
            self._log("decision", f"sub-question kept {len(got)} moment(s): {sq}")
        # round robin so every sub-question contributes evidence, without duplicate moments
        seen = set()
        for i in range(self.cfg.max_moments):
            for got in per_sub:
                if i < len(got):
                    key = (got[i]["video_id"], round(got[i]["start"]))
                    if key not in seen and len(evidence) < self.cfg.max_moments:
                        seen.add(key)
                        evidence.append(got[i])

        # summary questions: compress long windows for the prompt (NLI still checks the raw text)
        if plan["type"] == "summary" and evidence and self._budget_left(reserve=1):
            m = evidence[0]
            summary = self._call("summarize_window", video_id=m["video_id"], start=max(0.0, m["start"] - 30),
                                 end=m["end"] + 30)
            if summary:
                evidence[0] = {**m, "prompt_text": summary}

        if not evidence:
            reason = ("the step limit was reached before any evidence was found"
                      if self.stopped_reason else "no search found usable evidence (all below the no-match threshold)")
            self._log("answer", f"no evidence: answer 'not found' ({reason})")
            ans = self.ans.answer_from_moments(question, [], search_mode="agent")
            ans["reason"] = reason
            return self._result(ans, plan, src, t0)

        instruction = ""
        if len(plan["sub_questions"]) > 1:
            instruction = "Answer every part: " + " ".join(f"({i}) {s}" for i, s in
                                                          enumerate(plan["sub_questions"], 1))
        self.steps_used += 1                                # the reserved step: final answer
        ans = self.ans.answer_from_moments(question, evidence, instruction=instruction, search_mode="agent")
        self._log("answer", f"status={ans['status']}, grounded={ans['grounded']}, "
                            f"{len(ans['sources'])} source(s)")

        # verify -> repair: regenerate with the strict prompt, then drop unsupported sentences
        tries = 0
        while ans["grounded"] is False and ans.get("grounding") and tries < self.cfg.agent_max_verify:
            if not self._budget_left():
                self._log("stop", "grounding failed but no budget left to regenerate")
                self.stopped_reason = self.stopped_reason or "step_limit"
                break
            tries += 1
            self.steps_used += 1
            bad = [s["sentence"] for s in ans["grounding"]["sentences"] if s["supported"] is False]
            self._log("decision", f"grounding check failed for {len(bad)} sentence(s); regenerate with "
                                  f"the strict prompt (try {tries})")
            again = self.ans.answer_from_moments(
                question, evidence, prompt_version="v2", temperature=0.0, search_mode="agent",
                instruction=(instruction + " Only state facts that are written in the evidence. "
                             "Do not repeat these unsupported statements: " + " | ".join(bad)).strip())
            better = (again["status"] == "not_found") or (
                (again.get("grounding") or {}).get("faithfulness") or 0) > (ans["grounding"]["faithfulness"] or 0)
            self._log("verify", f"regenerated: status={again['status']}, grounded={again['grounded']}; "
                                f"{'keep new answer' if better else 'keep previous answer'}")
            if better:
                ans = again
        if ans["grounded"] is False and ans.get("grounding"):
            kept = [s["sentence"] for s in ans["grounding"]["sentences"] if s["supported"] is not False]
            if kept and any(s["supported"] for s in ans["grounding"]["sentences"]):
                ans["answer"] = " ".join(kept)
                ans["sources"] = [s for s in ans["sources"] if s["n"] in set(citations_in(ans["answer"]))
                                  or s.get("auto")]
                ans["status"] = "answered_trimmed"
                ans["grounded"] = True
                ans["warnings"].append("unsupported sentences were removed by the agent")
                self._log("decision", f"removed unsupported sentence(s); kept {len(kept)} supported one(s)")
            else:
                ans["warnings"].append("the evidence is insufficient to give a fully supported answer")
                self._log("decision", "no sentence is supported: report insufficient evidence")
        return self._result(ans, plan, src, t0)

    def _result(self, ans, plan, src, t0):
        ans.update(plan=plan, plan_source=src, trace=self.trace, steps_used=self.steps_used,
                   stopped_reason=self.stopped_reason)
        ans["timing"]["agent_s"] = round(time.perf_counter() - t0, 3)
        return ans


def _summarize_result(result):
    if result is None:
        return None
    if isinstance(result, list):
        out = []
        for m in result[:3]:
            s = (f"{str(m.get('video_id', ''))[:12]} {format_timestamp(m.get('start', 0))}-"
                 f"{format_timestamp(m.get('end', 0))}")
            if m.get("confidence") is not None:
                s += f" conf={m['confidence']:.2f}"
            if m.get("no_match"):
                s += " NO_MATCH"
            out.append(s)
        return f"{len(result)} moment(s): " + "; ".join(out)
    return _shorten(str(result), 140)


def _trace_line(s):
    extra = ""
    if s.get("args"):
        extra += f" args={ {k: (round(v, 1) if isinstance(v, float) else v) for k, v in s['args'].items()} }"
    if s.get("result"):
        extra += f"\n         -> {s['result']}"
    if s.get("next_query"):
        extra += f"\n         next query: {s['next_query']!r}"
    ms = f" ({s['ms']} ms)" if s.get("ms") is not None else ""
    return f"  {s['step']:>2}. [{s['kind']}] {s['detail']}{ms}{extra}"


def show_trace(ans):
    print(f"Agent trace for: {ans['question']}")
    print(f"  plan ({ans.get('plan_source')}): {ans.get('plan')}")
    for s in ans.get("trace", []):
        print(_trace_line(s))
    print(f"  steps used: {ans.get('steps_used')} | stopped: {ans.get('stopped_reason') or 'no'}")


# =============================================================================================
# C4. Answer metrics
# =============================================================================================

def range_hit(source, q, is_hit: Optional[Callable] = None) -> bool:
    """Does a cited moment overlap the true answer range? Uses Person A's is_hit rule when given
    (overlap >= min(5 s, half of the range), same video); a plain overlap test otherwise."""
    span = {"video_id": source["video_id"], "start": source["start"], "end": source["end"]}
    if is_hit is not None:
        return bool(is_hit(span, q))
    return span["video_id"] == q["video_id"] and any(
        min(span["end"], e) - max(span["start"], s) > 0 for s, e in q["ranges"])


def rouge_l(prediction: str, reference: str) -> float:
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(scorer.score(reference, prediction)["rougeL"].fmeasure)


def bertscore_f1(predictions, references, model_type: str = "distilbert-base-uncased"):
    """BERTScore F1 per pair. distilbert keeps it fast on a T4/CPU (roberta-large is the default of the
    library, slower and 1.4 GB); this choice is reported next to the numbers."""
    if not predictions:
        return []
    from bert_score import score
    _, _, f1 = score(list(predictions), list(references), model_type=model_type, verbose=False)
    return [float(x) for x in f1]


def score_record(rec, q, is_hit=None):
    """Per-question metrics for one system answer. Retrieval (evidence) and generation are separated:
    evidence_hit = did the moments given to the LLM contain the true range (a retrieval property)."""
    ans = rec["answer"]
    answerable = q["qtype"] != "off-topic"
    abstained = ans["status"] == "not_found"
    out = {"qid": q["qid"], "qtype": q["qtype"], "answerable": answerable, "status": ans["status"],
           "abstained": abstained, "correct_abstention_decision": abstained != answerable,
           "grounded": ans.get("grounded"), "n_sources": len(ans.get("sources", [])),
           "latency_s": rec.get("latency_s"), "llm_calls": rec.get("llm_calls"),
           "steps": ans.get("steps_used")}
    g = ans.get("grounding")
    out["faithfulness"] = g["faithfulness"] if g and not abstained else None
    if answerable:
        moms = ans.get("moments") or []
        out["evidence_hit"] = any(range_hit(m, q, is_hit) for m in moms) if moms else False
        srcs = ans.get("sources", [])
        if srcs and not abstained:
            hits = [range_hit(s, q, is_hit) for s in srcs]
            out["citation_precision"] = sum(hits) / len(hits)
            out["citation_hit"] = any(hits)
        else:
            out["citation_precision"], out["citation_hit"] = None, (False if not abstained else None)
        out["prediction"] = "" if abstained else strip_citations(ans["answer"])
        out["reference"] = q.get("reference_answer", "")
    return out


def summarize_scores(rows, bertscores=None):
    """Aggregate per-question rows into one line per system. None values are skipped."""
    import statistics as st

    def mean(vals):
        vals = [float(v) for v in vals if v is not None]
        return round(st.mean(vals), 3) if vals else None

    ans_rows = [r for r in rows if r["answerable"]]
    off_rows = [r for r in rows if not r["answerable"]]
    summary = {
        "n_questions": len(rows), "n_answerable": len(ans_rows), "n_off_topic": len(off_rows),
        "abstention_acc": mean([r["correct_abstention_decision"] for r in rows]),
        "offtopic_refusal_rate": mean([r["abstained"] for r in off_rows]),
        "false_refusal_rate": mean([r["abstained"] for r in ans_rows]),
        "evidence_hit": mean([r.get("evidence_hit") for r in ans_rows]),
        "citation_hit": mean([r.get("citation_hit") for r in ans_rows]),
        "citation_precision": mean([r.get("citation_precision") for r in ans_rows]),
        "faithfulness": mean([r.get("faithfulness") for r in rows]),
        "grounded_rate": mean([r["grounded"] for r in rows if not r["abstained"] and r["grounded"] is not None]),
        "rougeL": mean([r.get("rougeL") for r in ans_rows]),
        "bertscore_f1": mean([r.get("bertscore_f1") for r in ans_rows]),
        "latency_s": mean([r.get("latency_s") for r in rows]),
        "llm_calls": mean([r.get("llm_calls") for r in rows]),
    }
    return summary


def run_system(name, answer_fn, questions, is_hit=None, llm=None, compute_bertscore=True,
               bertscore_model="distilbert-base-uncased", verbose=True):
    """Run one system (a function question_dict -> Answer) on the same questions and score it.
    Exceptions are recorded as failures instead of stopping the whole evaluation."""
    rows, records = [], []
    for i, q in enumerate(questions, 1):
        calls0 = _llm_calls(llm)
        t0 = time.perf_counter()
        try:
            ans = answer_fn(q)
        except Exception as e:
            ans = {"question": q["question"], "answer": f"[system error: {type(e).__name__}: {e}]",
                   "status": "system_error", "grounded": None, "sources": [], "moments": [], "warnings": []}
        rec = {"system": name, "qid": q["qid"], "answer": ans, "latency_s": round(time.perf_counter() - t0, 2),
               "llm_calls": _llm_calls(llm) - calls0 if llm is not None else None}
        records.append(rec)
        row = score_record(rec, q, is_hit)
        if row["answerable"]:
            row["rougeL"] = rouge_l(row["prediction"], row["reference"]) if row["prediction"] else 0.0
        rows.append(row)
        if verbose:
            print(f"  [{name}] {i}/{len(questions)} {q['qid']} {q['qtype']:<11} -> {ans['status']:<18} "
                  f"({rec['latency_s']} s)")
    if compute_bertscore:
        idx = [i for i, r in enumerate(rows) if r["answerable"] and r["prediction"]]
        f1 = bertscore_f1([rows[i]["prediction"] for i in idx], [rows[i]["reference"] for i in idx],
                          bertscore_model)
        for r in rows:
            if r["answerable"]:
                r["bertscore_f1"] = 0.0                     # an abstention on an answerable question scores 0
        for i, f in zip(idx, f1):
            rows[i]["bertscore_f1"] = f
    for r in rows:
        r["system"] = name
    return rows, records


def _llm_calls(llm):
    if llm is None:
        return 0
    c = getattr(llm, "calls", 0)
    return len(c) if isinstance(c, list) else int(c)


def records_to_jsonable(records):
    """Answer dicts contain numpy floats and long moment texts; keep what a reader needs."""
    out = []
    for r in records:
        a = r["answer"]
        out.append({
            "system": r["system"], "qid": r["qid"], "question": a.get("question"), "answer": a.get("answer"),
            "status": a.get("status"), "grounded": a.get("grounded"), "reason": a.get("reason"),
            "sources": [{k: s[k] for k in ("n", "video_id", "title", "start", "end", "label", "auto")}
                        for s in a.get("sources", [])],
            "warnings": a.get("warnings", []), "latency_s": r.get("latency_s"), "llm_calls": r.get("llm_calls"),
            "plan": a.get("plan"), "plan_source": a.get("plan_source"), "steps_used": a.get("steps_used"),
            "stopped_reason": a.get("stopped_reason"),
            "trace": [{k: v for k, v in s.items() if k in ("step", "kind", "detail", "tool", "result", "next_query")}
                      for s in a.get("trace", [])],
            "grounding": [{"sentence": s["sentence"], "entailment": s["entailment"], "supported": s["supported"]}
                          for s in (a.get("grounding") or {}).get("sentences", [])],
        })
    return json.loads(json.dumps(out, default=float))


def compare_prompt_settings(answerer: RAGAnswerer, questions, versions=("v1", "v2"), temperatures=(0.0, 0.3),
                            is_hit=None, verbose=True):
    """C1 experiment on DEVELOPMENT questions: retrieve once per question, then generate with every
    (prompt version, temperature) pair so only the generation changes."""
    cache = {}
    for q in questions:
        cache[q["qid"]] = answerer.search(q["question"], q.get("video_id"))
    all_rows = []
    for v in versions:
        for t in temperatures:
            name = f"prompt {v}, T={t}"

            def fn(q, v=v, t=t):
                moments, mode = cache[q["qid"]]
                return answerer.answer_from_moments(q["question"], moments, v, t, search_mode=mode)

            rows, _ = run_system(name, fn, questions, is_hit, answerer.llm, compute_bertscore=False,
                                 verbose=verbose)
            s = summarize_scores(rows)
            s.update(system=name, prompt_version=v, temperature=t)
            all_rows.append(s)
    return all_rows


def choose_prompt_setting(rows):
    """Selection rule fixed in advance: highest faithfulness, then abstention accuracy, then ROUGE-L."""
    key = lambda r: (r["faithfulness"] or 0, r["abstention_acc"] or 0, r["rougeL"] or 0)
    best = max(rows, key=key)
    return best["prompt_version"], best["temperature"]
