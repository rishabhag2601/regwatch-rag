"""Step 5b: calibrate the LLM judge against YOUR labels.

Shows ~15 answered questions (question, answer, cited source texts), asks you three
yes/no questions each, saves your labels, then compares them with the judge:
agreement % and Cohen's kappa (agreement corrected for chance).

Tools: input() for labelling, json for files, random (fixed seed) for the sample.
Labels are saved after every answer to eval/results/human_labels.jsonl,
so you can stop (Ctrl+C) and re-run to continue.

Run:  python label_judge.py           (label, then report)
      python label_judge.py --report  (report only)
      python label_judge.py --report --judged eval/results/generation_judged_<judge>.jsonl
            (compare your labels with a specific judge's run, e.g. Llama vs a Bedrock model)
"""
import json
import random
import re
import sys
from pathlib import Path

GEN = Path("eval/results/generations.jsonl")
JUDGED = Path(sys.argv[sys.argv.index("--judged") + 1]) if "--judged" in sys.argv \
    else Path("eval/results/generation_judged.jsonl")
LABELS = Path("eval/results/human_labels.jsonl")
N = 15

DIMS = {   # name -> (question shown to you, how to read the judge's verdict)
    "faithful": ("Is EVERYTHING in the answer supported by the cited sources?",
                 lambda j: j.get("faith", {}).get("faithful", 0) >= 4),
    "citations_ok": ("Does EACH [n] point to a source that actually says that?",
                     lambda j: j.get("faith", {}).get("citations_ok") is True),
    "answers_question": ("Does it answer WHAT WAS ASKED (not just something related)?",
                         lambda j: j["correct"].get("verdict") == "correct" if "correct" in j else None),
}


def load(p):
    return [json.loads(line) for line in p.open() if line.strip()] if p.exists() else []


def sample(judged):
    answered = [j for j in judged if j["kind"] == "answerable" and not j["refused"]]
    missed = [j for j in answered if not j.get("cites_gold")]
    rest = [j for j in answered if j.get("cites_gold")]
    random.Random(7).shuffle(rest)
    return (missed + rest)[:N]


def yes_no(prompt):
    while True:
        a = input(f"  {prompt} [y/n] ").strip().lower()
        if a in ("y", "n"):
            return a == "y"


def label(items, texts):
    done = {l["q"] for l in load(LABELS)}
    todo = [j for j in items if j["q"] not in done]
    for k, j in enumerate(todo, 1):
        print("\n" + "=" * 100)
        print(f"[{len(done) + k}/{len(items)}] Q: {j['q']}")
        if j.get("expected_answer"):
            print(f"Expected (reference): {j['expected_answer']}")
        print(f"\nANSWER:\n{j['answer']}\n")
        src_text = dict(zip([s["n"] for s in j["sources"]], texts[j["q"]]))
        cited = sorted({n for g in re.findall(r"\[([^\]]+)\]", j["answer"])
                        for n in [p.strip() for p in g.split(",")] if n.isdigit()}, key=int)
        for n in cited:
            s = next((s for s in j["sources"] if s["n"] == int(n)), None)
            if s:
                print(f"--- source [{n}] {s['doc'][:50]} p{s['page']} ---\n{src_text.get(int(n), '')[:1400]}\n")
        rec = {"q": j["q"]}
        for dim, (question, _) in DIMS.items():
            rec[dim] = yes_no(question)
        with LABELS.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(h == m for h, m in pairs) / n
    ph, pm = sum(h for h, _ in pairs) / n, sum(m for _, m in pairs) / n
    pe = ph * pm + (1 - ph) * (1 - pm)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def report(judged):
    by_q = {j["q"]: j for j in judged}
    labels = load(LABELS)
    print(f"\n== Judge vs human ({len(labels)} labelled answers, judge llama3.1:8b) ==")
    print(f"  {'dimension':18} {'n':>3} {'human yes':>10} {'judge yes':>10} {'agree':>6} {'kappa':>6}")
    for dim, (_, judge_says) in DIMS.items():
        pairs = [(l[dim], judge_says(by_q[l["q"]])) for l in labels
                 if l["q"] in by_q and judge_says(by_q[l["q"]]) is not None]
        if not pairs:
            continue
        agree = sum(h == m for h, m in pairs) / len(pairs)
        k = kappa(pairs)
        print(f"  {dim:18} {len(pairs):3} {sum(h for h, _ in pairs):10} {sum(m for _, m in pairs):10} "
              f"{agree:6.0%} {k:6.2f}")
    print("  kappa: >0.6 reliable | 0.2-0.6 weak | ~0 no better than chance")
    print("\n== Disagreements ==")
    for l in labels:
        j = by_q.get(l["q"])
        if not j:
            continue
        for dim, (_, judge_says) in DIMS.items():
            m = judge_says(j)
            if m is not None and m != l[dim]:
                print(f"  [{dim}] you={'yes' if l[dim] else 'no'} judge={'yes' if m else 'no'} | {l['q'][:70]}")


if __name__ == "__main__":
    judged = load(JUDGED)
    if "--report" not in sys.argv:
        texts = {g["q"]: g.get("source_texts", []) for g in load(GEN)}
        try:
            label(sample(judged), texts)
        except KeyboardInterrupt:
            print("\nStopped - your labels so far are saved. Re-run to continue.")
    report(judged)