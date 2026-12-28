import json, sys, time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.context import assemble


def equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 0.010000001
    return a == b


def main():
    cases = json.loads((root / "evaluation/golden_set.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        start = time.perf_counter()
        actual = assemble(case["question"])
        elapsed = (time.perf_counter() - start) * 1000
        expected = case["expected"]
        passed = equal({k: actual.get(k) for k in expected}, expected)
        results.append(
            dict(
                id=case["id"],
                question=case["question"],
                kind=case["kind"],
                passed=passed,
                expected=expected,
                actual=actual,
                ms=round(elapsed, 3),
            )
        )
    n = sum(r["passed"] for r in results)
    summary = dict(
        correct=n,
        total=len(results),
        percent=round(100 * n / len(results), 2),
        results=results,
    )
    (root / "evaluation/results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f'{n}/{len(results)} = {summary["percent"]}%')
    print("Failed:", [r["id"] for r in results if not r["passed"]])


if __name__ == "__main__":
    main()
