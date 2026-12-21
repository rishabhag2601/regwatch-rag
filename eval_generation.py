"""Step 5 eval: generation quality with a LOCAL LLM judge (no API needed).

Phase 1 (generate): run every question through answer.py (retrieval -> abstain check ->
the generator model set in answer.py, via Ollama) and cache the answers in eval/results/generations.jsonl.
Phase 2 (judge): a bigger, different local model (default llama3.1:8b via Ollama) grades
each answer: faithfulness 1-5, citation accuracy, and correctness against expected_answer.

Rule-based metrics need no judge: answer/refusal rates, citation present/valid,
and whether the gold page is among the cited sources.

Judge backends:
  ollama  (default) local model, JSON mode, temperature 0. Free, offline.
  bedrock Amazon Bedrock via boto3's Converse API, temperature 0. A larger model from a
          different family than the generator (Qwen), to reduce leniency and self-preference.

Tools: answer.py + search.py (RegWatch pipeline), ollama / boto3 (judge),
re, json, statistics, time, argparse.

Run:   ollama pull llama3.1:8b
       python eval_generation.py                  (generate + judge)
       python eval_generation.py --skip-generate  (re-judge cached answers)
Env:   JUDGE_MODEL=mistral:7b python eval_generation.py   (another local judge)
       JUDGE_BACKEND=bedrock JUDGE_MODEL=<model or inference-profile ID> AWS_REGION=ap-south-1 \
           python eval_generation.py --skip-generate
       AWS credentials come from your AWS profile (aws configure); never put keys in this repo.
"""
import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path

import ollama

CACHE = Path("eval/results/generations.jsonl")
DETAILS = Path("eval/results/generation_judged.jsonl")          # latest run (label_judge reads it)
JUDGE_BACKEND = os.getenv("JUDGE_BACKEND", "ollama")             # ollama | bedrock
JUDGE = os.getenv("JUDGE_MODEL", "llama3.1:8b")
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
REFUSAL = re.compile(r"couldn.?t find this", re.I)

FAITH_PROMPT = """You are grading an answer from a document question-answering system.

Sources:
{sources}

Question: {q}
Answer: {a}

Check every statement in the answer against the sources.
- "faithful": 1 to 5. 5 = every statement is directly supported by the sources.
  3 = some statements are not in the sources. 1 = mostly unsupported or contradicted.
- "citations_ok": true if each [n] points to a source that supports the statement it is attached to.
- "unsupported": the first statement not supported by the sources, or "".
Reply with JSON only: {{"faithful": <1-5>, "citations_ok": <true or false>, "unsupported": "<text>"}}"""

CORRECT_PROMPT = """Question: {q}
Reference answer: {ref}
System answer: {a}

Does the system answer state the key fact of the reference answer? Wording may differ.
Extra correct detail is fine. Reply with JSON only: {{"verdict": "correct" or "partial" or "wrong"}}"""


def load(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def generate():
    """Phase 1: run the real pipeline and cache answers + the source texts it saw."""
    from answer import MODEL, answer
    from search import client, search

    items = [dict(g, kind="answerable") for g in load("eval/golden.jsonl")]
    items += [dict(u, kind="unanswerable") for u in load("eval/unanswerable.jsonl")]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("w") as f:
        for i, it in enumerate(items, 1):
            start = time.perf_counter()
            r = answer(it["q"])
            it["seconds"] = round(time.perf_counter() - start, 2)
            it["answer"], it["sources"] = r["answer"], r["sources"]
            it["abstained"] = r.get("abstained", False)
            it["generator"] = MODEL
            # Same retrieval answer() used, to give the judge the source texts
            it["source_texts"] = [] if it["abstained"] else [c["text"] for _, c in search(it["q"], top_n=5)]
            f.write(json.dumps(it) + "\n")
            print(f"  [{i}/{len(items)}] {it['seconds']:5.1f}s  {it['q'][:60]}")
    client.close()


def parse_json(text):
    """Models without a JSON mode may wrap the JSON in prose or ``` fences: take the {...} part."""
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


def _ask_ollama(prompt):
    r = ollama.chat(model=JUDGE, messages=[{"role": "user", "content": prompt}],
                    format="json", options={"temperature": 0})
    return r["message"]["content"]


_bedrock = None


def _ask_bedrock(prompt):
    global _bedrock
    if _bedrock is None:
        import boto3
        from botocore.config import Config
        _bedrock = boto3.client("bedrock-runtime", region_name=AWS_REGION,
                                config=Config(retries={"max_attempts": 8, "mode": "adaptive"}))
    r = _bedrock.converse(
        modelId=JUDGE,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"temperature": 0, "maxTokens": 2000},   # room for reasoning models
    )
    USAGE["input_tokens"] += r["usage"]["inputTokens"]
    USAGE["output_tokens"] += r["usage"]["outputTokens"]
    # Reasoning models (e.g. gpt-oss) return a reasoningContent block before the answer:
    # keep only the text blocks.
    return "".join(b["text"] for b in r["output"]["message"]["content"] if "text" in b)


def ask_judge(prompt):
    t0 = time.time()
    try:
        text = _ask_bedrock(prompt) if JUDGE_BACKEND == "bedrock" else _ask_ollama(prompt)
        return parse_json(text)
    except Exception as e:                      # bad JSON or model error: record, don't crash
        return {"judge_error": str(e)[:120]}
    finally:
        USAGE["calls"] += 1
        USAGE["seconds"] += time.time() - t0


def judge(items, progress=None):
    """progress: optional callback(done, total), used by judge_ui.py for a progress bar."""
    for i, it in enumerate(items, 1):
        if progress:
            progress(i, len(items))
        it["refused"] = it["abstained"] or bool(REFUSAL.search(it["answer"]))
        groups = re.findall(r"\[([^\]]+)\]", it["answer"])          # [1]  [1, 2, 5]  [1, page 8]
        cites = [int(p.strip()) for g in groups for p in g.split(",") if p.strip().isdigit()]
        it["format_ok"] = bool(groups) and all(re.fullmatch(r"\d+", g.strip()) for g in groups)
        it["cites_any"] = bool(cites)
        it["cites_valid"] = bool(cites) and all(1 <= n <= len(it["sources"]) for n in cites)
        if it["kind"] == "answerable":
            gold = {(it["doc"], p) for p in [it["page"], *it.get("alt_pages", [])]}
            cited = {(s["doc"], s["page"]) for s in it["sources"] if s["n"] in cites}
            it["cites_gold"] = bool(cited & gold)
        if it["refused"]:
            continue
        srcs = "\n\n".join(f"[{n}] {t}" for n, t in enumerate(it["source_texts"], 1))
        it["faith"] = ask_judge(FAITH_PROMPT.format(sources=srcs, q=it["q"], a=it["answer"]))
        if it.get("expected_answer"):
            it["correct"] = ask_judge(CORRECT_PROMPT.format(q=it["q"], ref=it["expected_answer"],
                                                            a=it["answer"]))
        print(f"  judged {i}/{len(items)}")
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", f"{JUDGE_BACKEND}-{JUDGE}")
    for path in (DETAILS, DETAILS.with_name(f"generation_judged_{slug}.jsonl")):
        with path.open("w") as f:
            for it in items:
                f.write(json.dumps({k: v for k, v in it.items() if k != "source_texts"}) + "\n")


def metrics(items):
    """The same numbers as report(), as a dict (judge_ui.py shows them side by side)."""
    ans = [i for i in items if i["kind"] == "answerable"]
    una = [i for i in items if i["kind"] == "unanswerable"]
    answered = [i for i in ans if not i["refused"]]
    rate = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None
    faith = [i["faith"]["faithful"] for i in answered if isinstance(i.get("faith", {}).get("faithful"), (int, float))]
    cit = [i["faith"]["citations_ok"] for i in answered if isinstance(i.get("faith", {}).get("citations_ok"), bool)]
    verdicts = [i["correct"].get("verdict") for i in answered if "correct" in i]
    return {
        "answered %": rate([not i["refused"] for i in ans]),
        "cites gold page %": rate([i["cites_gold"] for i in answered]),
        "citation format ok %": rate([i["format_ok"] for i in answered]),
        "faithfulness mean (judge)": round(statistics.mean(faith), 2) if faith else None,
        "faithful >=4 % (judge)": rate([f >= 4 for f in faith]),
        "citation accuracy % (judge)": rate(cit),
        "correct (judge)": sum(v == "correct" for v in verdicts),
        "partial (judge)": sum(v == "partial" for v in verdicts),
        "wrong (judge)": sum(v == "wrong" for v in verdicts),
        "judge errors": sum("judge_error" in i.get(k, {}) for i in answered for k in ("faith", "correct")),
        "unanswerable answered (hallucination risk)": sum(not i["refused"] for i in una),
    }


def pct(xs):
    return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "n/a"


def report(items):
    ans = [i for i in items if i["kind"] == "answerable"]
    una = [i for i in items if i["kind"] == "unanswerable"]
    answered = [i for i in ans if not i["refused"]]
    gen = items[0].get("generator", "?") if items else "?"
    print(f"\n== Generation eval (generator {gen}, judge {JUDGE_BACKEND}:{JUDGE}) ==")
    errors = sum(1 for i in items for k in ("faith", "correct") if "judge_error" in i.get(k, {}))
    print(f"  judge calls {USAGE['calls']}, errors {errors}, avg {USAGE['seconds'] / max(USAGE['calls'], 1):.1f} s/call"
          + (f", tokens in/out {USAGE['input_tokens']}/{USAGE['output_tokens']}" if JUDGE_BACKEND == "bedrock" else ""))
    print(f"Answerable ({len(ans)}):")
    print(f"  answered                  {pct([not i['refused'] for i in ans])}")
    print(f"  cites at least one source {pct([i['cites_any'] for i in answered])}")
    print(f"  all [n] numbers valid     {pct([i['cites_valid'] for i in answered])}")
    print(f"  cites the gold page       {pct([i['cites_gold'] for i in answered])}")
    print(f"  citation format as asked  {pct([i['format_ok'] for i in answered])}  (only [n], no pages or lists)")
    faith = [i["faith"]["faithful"] for i in answered if isinstance(i.get("faith", {}).get("faithful"), (int, float))]
    if faith:
        print(f"  faithfulness (1-5)        mean {statistics.mean(faith):.2f} | "
              f"faithful (>=4) {pct([f >= 4 for f in faith])}")
    cit = [i["faith"]["citations_ok"] for i in answered if isinstance(i.get("faith", {}).get("citations_ok"), bool)]
    print(f"  citation accuracy (judge) {pct(cit)}")
    verdicts = [i["correct"].get("verdict") for i in answered if "correct" in i]
    if verdicts:
        print(f"  correctness ({len(verdicts)} with reference): " + ", ".join(
            f"{v} {sum(x == v for x in verdicts)}" for v in ("correct", "partial", "wrong")))
    errors = sum("judge_error" in i.get("faith", {}) or "judge_error" in i.get("correct", {}) for i in answered)
    print(f"  judge errors (bad JSON)   {errors}")
    print(f"Unanswerable ({len(una)}):")
    print(f"  refused by threshold      {sum(i['abstained'] for i in una)}")
    print(f"  refused by the LLM        {sum(i['refused'] and not i['abstained'] for i in una)}")
    leaked = [i for i in una if not i["refused"]]
    print(f"  ANSWERED (hallucination risk) {len(leaked)}")
    for i in leaked:
        print(f"    - {i['q'][:70]}\n      -> {i['answer'][:150]!r}")
    secs = [i["seconds"] for i in items if not i["abstained"]]
    if secs:
        print(f"Latency per answered question: mean {statistics.mean(secs):.1f}s | max {max(secs):.1f}s")

    print("\n== Lowest faithfulness (inspect these) ==")
    worst = sorted([i for i in answered if isinstance(i.get("faith", {}).get("faithful"), (int, float))],
                   key=lambda i: i["faith"]["faithful"])[:5]
    for i in worst:
        print(f"  {i['faith']['faithful']}  {i['q'][:65]}\n     unsupported: {i['faith'].get('unsupported', '')[:120]!r}")
    print("\n== Judged wrong ==")
    for i in answered:
        if i.get("correct", {}).get("verdict") == "wrong":
            print(f"  {i['q'][:65]}\n     expected: {i['expected_answer'][:80]!r}\n     got: {i['answer'][:120]!r}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-generate", action="store_true", help="re-judge cached answers")
    args = p.parse_args()
    if not args.skip_generate:
        print("Phase 1: generating answers with the model in answer.py...")
        generate()
    items = load(CACHE)
    print(f"Phase 2: judging with {JUDGE_BACKEND}:{JUDGE}...")
    judge(items)
    report(items)