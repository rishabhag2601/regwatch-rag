"""Judge comparison UI: run two LLM judges on the same cached answers and compare them.

What it shows:
  1. Metrics side by side (rule-based metrics are the same for both; judge metrics differ).
  2. Disagreements: every question where the judges give a different verdict, with the answer.
  3. Agreement with YOUR labels (Cohen's kappa per judge), if you have labelled answers
     with label_judge.py. This decides which judge to trust.
  4. Inspect one question: sources, answer and both verdicts.

Tools: streamlit (UI), pandas (tables), eval_generation.py (judging + metrics),
label_judge.py (your labels + kappa). Judges: Ollama (local) or Amazon Bedrock (boto3).

Run:  pip install streamlit pandas
      AWS_PROFILE=regwatch streamlit run judge_ui.py
Needs eval/results/generations.jsonl (run `python eval_generation.py` once to create it).
"""
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

import eval_generation as eg
import label_judge as lj

RESULTS = Path("eval/results")

st.set_page_config(page_title="RegWatch judge comparison", layout="wide")
st.title("RegWatch: compare LLM judges")


def slug(backend, model):
    return re.sub(r"[^A-Za-z0-9.]+", "-", f"{backend}-{model}")


def judged_path(backend, model):
    return RESULTS / f"generation_judged_{slug(backend, model)}.jsonl"


def run_judge(backend, model, region):
    """Judge the cached answers with one judge, showing a progress bar. Saves its own file."""
    items = eg.load(eg.CACHE)                       # fresh copy: judge() adds fields to items
    eg.JUDGE_BACKEND, eg.JUDGE, eg.AWS_REGION = backend, model, region
    eg._bedrock = None                              # new client if the region changed
    for k in eg.USAGE:
        eg.USAGE[k] = 0
    bar = st.progress(0.0, text=f"Judging with {backend}:{model}...")
    eg.judge(items, progress=lambda i, n: bar.progress(i / n, text=f"{backend}:{model}  {i}/{n}"))
    bar.empty()
    return dict(eg.USAGE)


def load_judged(backend, model):
    p = judged_path(backend, model)
    return {j["q"]: j for j in eg.load(p)} if p.exists() else None


# ---------- sidebar: choose two judges ----------
st.sidebar.header("Judges")
judges = []
for name, default_backend, default_model in (("A", "ollama", "llama3.1:8b"),
                                             ("B", "bedrock", "openai.gpt-oss-120b-1:0")):
    st.sidebar.subheader(f"Judge {name}")
    backend = st.sidebar.selectbox("Backend", ["ollama", "bedrock"], key=f"b{name}",
                                   index=["ollama", "bedrock"].index(default_backend))
    model = st.sidebar.text_input("Model ID", default_model, key=f"m{name}")
    judges.append((name, backend, model))
region = st.sidebar.text_input("AWS region (Bedrock)", "ap-south-1")
st.sidebar.caption("AWS keys come from your AWS profile (start with AWS_PROFILE=regwatch). "
                   "Never type keys into this app.")

if not eg.CACHE.exists():
    st.error(f"No cached answers at {eg.CACHE}. Run `python eval_generation.py` once first.")
    st.stop()

cols = st.columns(len(judges))
for col, (name, backend, model) in zip(cols, judges):
    with col:
        exists = judged_path(backend, model).exists()
        st.markdown(f"**Judge {name}:** `{backend}:{model}`  \n"
                    + ("saved results found" if exists else "no results yet"))
        if st.button(f"Run judge {name}" + (" again" if exists else ""), key=f"run{name}"):
            usage = run_judge(backend, model, region)
            st.success(f"Done: {usage['calls']} calls, {usage['seconds']:.0f} s"
                       + (f", tokens in/out {usage['input_tokens']}/{usage['output_tokens']}"
                          if backend == "bedrock" else ""))

loaded = [(name, backend, model, load_judged(backend, model)) for name, backend, model in judges]
ready = [(n, b, m, d) for n, b, m, d in loaded if d]
if not ready:
    st.info("Run at least one judge to see results.")
    st.stop()

tab_metrics, tab_diff, tab_human, tab_inspect = st.tabs(
    ["Metrics", "Disagreements", "Agreement with my labels", "Inspect a question"])

# ---------- 1. metrics side by side ----------
with tab_metrics:
    table = pd.DataFrame({f"{n}: {b}:{m}": eg.metrics(list(d.values())) for n, b, m, d in ready})
    st.dataframe(table)
    st.caption("Answered, gold page, format and unanswerable rows come from rules, so they match "
               "for both judges. Rows marked (judge) are where the judges can differ.")


def verdicts(j):
    f = j.get("faith", {})
    return {"faithful": f.get("faithful"), "citations_ok": f.get("citations_ok"),
            "correct": j.get("correct", {}).get("verdict"), "unsupported": f.get("unsupported", "")}


# ---------- 2. disagreements ----------
with tab_diff:
    if len(ready) < 2:
        st.info("Run both judges to compare them.")
    else:
        (na, _, _, a), (nb, _, _, b) = ready[0], ready[1]
        rows = []
        for q in b:
            if q not in a or not b[q].get("faith"):
                continue
            va, vb = verdicts(a[q]), verdicts(b[q])
            if (va["citations_ok"], va["correct"], (va["faithful"] or 0) >= 4) != \
               (vb["citations_ok"], vb["correct"], (vb["faithful"] or 0) >= 4):
                rows.append({"question": q,
                             f"{na} faithful": va["faithful"], f"{nb} faithful": vb["faithful"],
                             f"{na} citations ok": va["citations_ok"], f"{nb} citations ok": vb["citations_ok"],
                             f"{na} correct": va["correct"], f"{nb} correct": vb["correct"],
                             f"{nb} reason": vb["unsupported"]})
        st.write(f"**{len(rows)}** questions where the judges disagree.")
        if rows:
            st.dataframe(pd.DataFrame(rows))
            st.caption("Decide who is right for each one in the 'Inspect a question' tab. "
                       "Then label them with label_judge.py so kappa can settle it.")

# ---------- 3. agreement with human labels ----------
with tab_human:
    labels = lj.load(lj.LABELS)
    if not labels:
        st.info("No human labels yet. Run `python label_judge.py` and label ~15 answers, then reload.")
    else:
        rows = []
        for n, b, m, d in ready:
            for dim, (_, judge_says) in lj.DIMS.items():
                pairs = [(l[dim], judge_says(d[l["q"]])) for l in labels
                         if l["q"] in d and d[l["q"]].get("faith") and judge_says(d[l["q"]]) is not None]
                if pairs:
                    rows.append({"judge": f"{n}: {b}:{m}", "dimension": dim, "n": len(pairs),
                                 "agreement %": round(100 * sum(h == x for h, x in pairs) / len(pairs)),
                                 "kappa": round(lj.kappa(pairs), 2)})
        st.write(f"Compared against **{len(labels)}** answers you labelled.")
        st.dataframe(pd.DataFrame(rows))
        st.caption("kappa above 0.6: reliable · 0.2 to 0.6: weak · around 0: no better than chance. "
                   "The judge with the higher kappa agrees with you more.")

# ---------- 4. inspect one question ----------
with tab_inspect:
    gen = {g["q"]: g for g in eg.load(eg.CACHE)}
    answered = [q for q in ready[0][3] if ready[0][3][q].get("faith")]
    q = st.selectbox("Question", answered)
    if q:
        g = gen.get(q, {})
        st.markdown(f"**Answer:** {g.get('answer', '')}")
        if g.get("expected_answer"):
            st.markdown(f"**Expected:** {g['expected_answer']}")
        cols = st.columns(len(ready))
        for col, (n, b, m, d) in zip(cols, ready):
            with col:
                st.markdown(f"**Judge {n}** `{b}:{m}`")
                st.json(verdicts(d.get(q, {})))
        with st.expander("Retrieved sources"):
            for s, text in zip(g.get("sources", []), g.get("source_texts", [])):
                st.markdown(f"**[{s['n']}] {s['doc']} p.{s['page']}**")
                st.text(text[:1500])