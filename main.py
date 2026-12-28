import argparse
import json

from src.context import assemble
from src.service import api_key, execute, route, solve

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("question")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--route", action="store_true", help="Показать выбор модели без API"
    )
    modes.add_argument(
        "--hybrid",
        action="store_true",
        help="Платный запрос к выбранной Claude через Disputa",
    )
    modes.add_argument(
        "--escalate",
        action="store_true",
        help="Гибрид с одним возможным повтором через Sonnet (платно)",
    )
    args = p.parse_args()
    if args.route:
        model, reason = route(args.question)
        result = dict(model=model, route=reason)
    elif args.escalate:
        result = solve(args.question, api_key())
        result["final_answer"] = result["stages"][-1]["answer"]
    elif args.hybrid:
        result = execute(args.question, api_key())
    else:
        result = assemble(args.question)
    print(json.dumps(result, ensure_ascii=False, indent=2))
