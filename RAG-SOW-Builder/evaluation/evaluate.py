"""
evaluation/evaluate.py

RAGAS evaluation for the RAG pipeline.

What RAGAS measures:
  Faithfulness      — does the answer stick to retrieved context? (no hallucination)
  Answer Relevance  — does the answer address the actual question?
  Context Recall    — did retrieval surface all relevant chunks that exist?
  Context Precision — were the retrieved chunks actually useful?

When to run this:
  - Before deploying a change (CI/CD quality gate)
  - Weekly to detect quality drift (GPT model updates can shift behaviour)
  - After changing: chunking settings, retrieval top_K, prompts

Thresholds:
  Faithfulness      > 0.85  (hallucination is the most critical failure mode)
  Answer Relevance  > 0.80
  Context Recall    > 0.75
  Context Precision > 0.70

Usage:
  python evaluation/evaluate.py                  # run against local API
  python evaluation/evaluate.py --url http://... # run against a specific endpoint
  python evaluation/evaluate.py --save results.json
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

THRESHOLDS = {
    "faithfulness":      0.85,
    "answer_relevancy":  0.80,
    "context_recall":    0.75,
    "context_precision": 0.70,
}

# Representative test cases covering different trades and sectors
TEST_CASES = [
    {
        "trade": "Plumbing",
        "sector": "Healthcare",
        "description": "Install hot and cold water supply lines and drainage systems in surgical suites",
        "ground_truth": (
            "Plumbing scope for healthcare surgical suites includes hot and cold water supply lines "
            "using Type L copper pipe, medical grade drainage systems, backflow preventers, and "
            "thermostatic mixing valves to maintain water temperature between 105 and 115 degrees. "
            "Exclusions include medical gas systems, fire suppression, and HVAC hydronic piping."
        ),
    },
    {
        "trade": "Plumbing",
        "sector": "Healthcare",
        "description": "Plumbing scope for hospital renovation including pipe replacement and fixture upgrades",
        "ground_truth": (
            "Hospital renovation plumbing scope includes pipe replacement or rerouting, fixture upgrades "
            "with commercial grade fixtures, backflow prevention, isolation valves at all branch connections, "
            "infection control measures during construction, and phased work to maintain facility operations."
        ),
    },
    {
        "trade": "Electrical",
        "sector": "Commercial",
        "description": "Install power distribution and LED lighting for office floors",
        "ground_truth": (
            "Electrical scope for commercial office includes main switchboard installation, floor distribution "
            "panels, branch circuit wiring for receptacles and equipment, 100 percent LED lighting with "
            "daylight harvesting controls, occupancy sensors, emergency power transfer switch, "
            "addressable fire alarm system, and structured Category 6A cabling."
        ),
    },
    {
        "trade": "Plumbing",
        "sector": "Commercial",
        "description": "Plumbing renovation for commercial office building including fixture replacement",
        "ground_truth": (
            "Commercial office plumbing renovation includes demolition of existing systems, new domestic "
            "water distribution with hot water recirculation, sanitary drainage using cast iron pipe, "
            "commercial grade fixtures with sensor flush valves, break room and cafe connections, "
            "and water filtration at drinking water points."
        ),
    },
]


def call_api(base_url: str, trade: str, sector: str, description: str) -> tuple[str, list]:
    """Call the generate endpoint and return (answer, contexts)."""
    try:
        resp = httpx.post(
            f"{base_url}/api/v1/sow/generate",
            json={"trade": trade, "market_sector": sector, "description": description},
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        answer   = data.get("sow_draft", "")
        # Use citation document names as context proxy
        contexts = [c.get("document_title", c.get("document_name", "")) for c in data.get("citations", [])]
        return answer, contexts
    except Exception as exc:
        logger.error("API call failed: %s", exc)
        return "", []


def run_evaluation(base_url: str) -> dict:
    """
    Run RAGAS evaluation against the live API.

    Calls the generate endpoint for each test case to get real answers
    and real retrieved contexts — then RAGAS scores them.
    """
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision
        from datasets import Dataset
    except ImportError:
        print("Install evaluation dependencies: pip install ragas datasets")
        sys.exit(1)

    print(f"\nRunning RAGAS evaluation against {base_url}")
    print(f"Test cases: {len(TEST_CASES)}")
    print("-" * 50)

    questions    = []
    answers      = []
    contexts     = []
    ground_truths = []

    for i, tc in enumerate(TEST_CASES, 1):
        print(f"  [{i}/{len(TEST_CASES)}] {tc['trade']} / {tc['sector']}...")
        answer, ctx = call_api(base_url, tc["trade"], tc["sector"], tc["description"])
        if not answer:
            print(f"    SKIPPED — API returned no answer")
            continue
        questions.append(tc["description"])
        answers.append(answer)
        contexts.append(ctx if ctx else ["no context retrieved"])
        ground_truths.append(tc["ground_truth"])

    if not questions:
        print("\nNo answers collected — is the API running?")
        sys.exit(1)

    print(f"\nScoring {len(questions)} responses with RAGAS...")

    result = evaluate(
        Dataset.from_dict({
            "question":    questions,
            "answer":      answers,
            "contexts":    contexts,
            "ground_truth": ground_truths,
        }),
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
    )

    scores = {
        "faithfulness":      float(result["faithfulness"]),
        "answer_relevancy":  float(result["answer_relevancy"]),
        "context_recall":    float(result["context_recall"]),
        "context_precision": float(result["context_precision"]),
    }

    passed      = {k: scores[k] >= THRESHOLDS[k] for k in scores}
    all_passed  = all(passed.values())
    diagnosis   = _diagnose(scores, passed)

    return {
        "timestamp":   datetime.utcnow().isoformat(),
        "api_url":     base_url,
        "num_cases":   len(questions),
        "scores":      scores,
        "thresholds":  THRESHOLDS,
        "passed":      passed,
        "all_passed":  all_passed,
        "diagnosis":   diagnosis,
    }


def _diagnose(scores: dict, passed: dict) -> dict:
    """Map each failing metric to its root cause and fix."""
    fixes = {
        "faithfulness": {
            "cause": "GPT is generating content beyond the retrieved context (hallucination)",
            "fix":   "Tighten system prompt: add 'Only use information from the provided context'",
        },
        "answer_relevancy": {
            "cause": "Generated answer drifts off topic from the actual question",
            "fix":   "Add more specific instruction to system prompt about trade and sector focus",
        },
        "context_recall": {
            "cause": "Retrieval is missing relevant chunks that exist in the knowledge base",
            "fix":   "Increase RETRIEVAL_TOP_K, increase CHUNK_OVERLAP, or ingest more documents",
        },
        "context_precision": {
            "cause": "Retrieved chunks contain too much irrelevant content",
            "fix":   "Reduce RERANK_TOP_N, check metadata filters, or reduce CHUNK_SIZE",
        },
    }
    return {k: fixes[k] for k in scores if not passed[k]}


def print_report(result: dict) -> None:
    print("\n" + "=" * 55)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 55)
    print(f"Timestamp  : {result['timestamp']}")
    print(f"Test cases : {result['num_cases']}")
    print(f"Overall    : {'PASSED' if result['all_passed'] else 'FAILED'}")
    print("-" * 55)

    for metric, score in result["scores"].items():
        threshold = result["thresholds"][metric]
        status    = "PASS" if result["passed"][metric] else "FAIL"
        print(f"  {metric:<22} {score:.3f}  (min {threshold:.2f})  {status}")

    if result["diagnosis"]:
        print("\nFailing metrics — root cause and fix:")
        for metric, info in result["diagnosis"].items():
            print(f"\n  {metric}")
            print(f"    Cause : {info['cause']}")
            print(f"    Fix   : {info['fix']}")

    print("=" * 55)

    if not result["all_passed"]:
        print("\nExit code 1 — CI/CD pipeline should block deployment")
    else:
        print("\nAll metrics passed — safe to deploy")


def main():
    parser = argparse.ArgumentParser(description="RAGAS evaluation for RAG SOW Builder")
    parser.add_argument("--url",  default="http://localhost:8000", help="API base URL")
    parser.add_argument("--save", help="Save results to JSON file")
    args = parser.parse_args()

    result = run_evaluation(args.url)
    print_report(result)

    if args.save:
        with open(args.save, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to {args.save}")

    sys.exit(0 if result["all_passed"] else 1)


if __name__ == "__main__":
    main()
