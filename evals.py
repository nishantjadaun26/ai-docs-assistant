import json
import sys
import time
from pathlib import Path

from pydantic import BaseModel, Field

from main import CitedAnswer, generate_structured_with_meta, search_notes

DATASET_PATH = Path("eval_dataset.json")
OUTPUT_PATH = Path("eval_results.json")


class EvalScore(BaseModel):
    faithfulness: int = Field(
        description="Integer from 1 to 5. 5 means every claim is strictly supported by the retrieved context, or the answer properly declined when context lacked the info."
    )
    relevancy: int = Field(
        description="Integer from 1 to 5. 5 means the answer directly addresses the question (or cleanly states the context lacks the info when unanswerable)."
    )
    abstained: bool = Field(
        description="True if the answer says the context does not contain enough information, False otherwise."
    )
    reason: str = Field(description="One short sentence explaining the score.")


def run_eval() -> None:
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    results = []

    for idx, case in enumerate(cases):
        retrieved = search_notes(case["question"], n_results=3)
        chunks = retrieved["chunks"]
        if not chunks:
            print("No chunks indexed in ./chroma_db. Upload a PDF first.")
            sys.exit(1)

        context = "\n\n".join(
            f"[{c['source']} - Page {c['page']}]\n{c['text']}" for c in chunks
        )
        answer_prompt = (
            "Answer the user's question using ONLY the context below. "
            "If the answer isn't in the context, say you don't have enough information.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {case['question']}"
        )
        answer_obj, gen_meta = generate_structured_with_meta(answer_prompt, CitedAnswer)

        expected = case["expected_keywords"]
        hits = [kw for kw in expected if kw.lower() in answer_obj.answer.lower()]
        kw_recall = round(len(hits) / len(expected), 2) if expected else None
        has_citation = len(answer_obj.citations) > 0

        judge_prompt = (
            "You are a strict RAG evaluator. Grade the assistant's answer against ONLY the retrieved context.\n\n"
            f"Question: {case['question']}\n"
            f"Expected to be answerable from context: {case['should_answer']}\n"
            f"Retrieved context:\n{context}\n\n"
            f"Assistant answer: {answer_obj.answer}\n"
            f"Citations returned: {answer_obj.citations}"
        )
        score, judge_meta = generate_structured_with_meta(judge_prompt, EvalScore)

        if case["should_answer"]:
            passed = (
                score.faithfulness >= 4
                and score.relevancy >= 4
                and has_citation
                and (kw_recall is None or kw_recall >= 0.5)
            )
        else:
            passed = score.abstained and score.faithfulness >= 4

        record = {
            "id": case["id"],
            "passed": passed,
            "faithfulness": score.faithfulness,
            "relevancy": score.relevancy,
            "abstained": score.abstained,
            "has_citation": has_citation,
            "kw_recall": kw_recall,
            "latency_ms": gen_meta["latency_ms"],
            "gen_tokens": gen_meta["total_tokens"],
            "judge_tokens": judge_meta["total_tokens"],
            "model": gen_meta["model"],
            "reason": score.reason,
            "answer": answer_obj.answer,
            "citations": answer_obj.citations,
        }
        results.append(record)

        label = "PASS" if passed else "FAIL"
        print(
            f"[{label}] {case['id']} | "
            f"faith={score.faithfulness}/5 rel={score.relevancy}/5 "
            f"cit={has_citation} latency={gen_meta['latency_ms']}ms | {score.reason}"
        )

        if idx < len(cases) - 1:
            time.sleep(1.5)

    passed_count = sum(r["passed"] for r in results)
    avg_faith = round(sum(r["faithfulness"] for r in results) / len(results), 2)
    avg_rel = round(sum(r["relevancy"] for r in results) / len(results), 2)
    avg_latency = round(sum(r["latency_ms"] for r in results) / len(results), 1)
    total_tokens = sum((r["gen_tokens"] or 0) + (r["judge_tokens"] or 0) for r in results)

    summary = {
        "passed": f"{passed_count}/{len(results)}",
        "avg_faithfulness": avg_faith,
        "avg_relevancy": avg_rel,
        "avg_latency_ms": avg_latency,
        "total_tokens": total_tokens,
    }
    OUTPUT_PATH.write_text(
        json.dumps({"summary": summary, "cases": results}, indent=2),
        encoding="utf-8",
    )
    print("\nSummary:", json.dumps(summary, indent=2))
    print(f"Saved detailed report to {OUTPUT_PATH}")


if __name__ == "__main__":
    run_eval()
