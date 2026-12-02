from __future__ import annotations

import argparse
import json
import sys

from ddc_demo import DemoRecommender


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def print_result(result: dict) -> None:
    print(
        f"{result['dataset']}/{result['backbone']}/{result['variant']} | "
        f"user={result['user_index']} | {result['user_id']}"
    )
    print("rank | test | popularity | score | item_id")
    print("-" * 100)
    for row in result["recommendations"]:
        marker = "YES" if row["is_test_item"] else ""
        print(
            f"{row['rank']:>4} | {marker:^4} | {row['train_popularity']:>10} | "
            f"{row['score']:>10.6f} | {row['item_id']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo Top-K từ model Baseline và DDC đã huấn luyện.")
    parser.add_argument("--dataset", required=True, choices=["yelp", "amazon-book"])
    parser.add_argument("--model", required=True, choices=["mf", "lightgcn"])
    parser.add_argument("--variant", choices=["baseline", "ddc", "both"], default="both")
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument("--user-index", type=int, default=100)
    identity.add_argument("--user-id")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    variants = ["baseline", "ddc"] if args.variant == "both" else [args.variant]
    outputs = []
    for variant in variants:
        model = DemoRecommender(args.dataset, args.model, variant, args.device)
        outputs.append(
            model.recommend(
                user_index=None if args.user_id else args.user_index,
                user_id=args.user_id,
                topk=args.topk,
            )
        )

    if args.as_json:
        print(json.dumps(outputs, ensure_ascii=False, indent=2))
        return
    for index, output in enumerate(outputs):
        if index:
            print()
        print_result(output)


if __name__ == "__main__":
    main()

