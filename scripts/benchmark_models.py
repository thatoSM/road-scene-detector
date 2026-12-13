"""Step 8: score a model on the TEST split so results can be compared with other people's.

    python scripts\\benchmark_models.py --weights models\\best.onnx --data data\\yolo --name yolo26s-mine
Writes results\\<name>.json and results\\<name>.md. Then rebuild the table:
    python scripts\\benchmark_models.py --leaderboard results
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.evalbench import (  # noqa: E402
    leaderboard_markdown,
    load_predictor,
    load_results,
    result_markdown,
    run_benchmark,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, help=".onnx or .pt file")
    p.add_argument("--data", type=Path, default=Path("data/yolo"),
                   help="folder with images/<split> and labels/<split>")
    p.add_argument("--split", default="test")
    p.add_argument("--name", help="short model name for the table, e.g. yolo26s-mine")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--leaderboard", type=Path, metavar="RESULTS_DIR",
                   help="just (re)build LEADERBOARD.md from the JSON files in this folder")
    args = p.parse_args()

    if args.leaderboard:
        results = load_results(args.leaderboard)
        if not results:
            sys.exit(f"No benchmark JSON files in {args.leaderboard}")
        md = leaderboard_markdown(results)
        (args.leaderboard / "LEADERBOARD.md").write_text(md + "\n")
        print(md)
        return
    if not args.weights:
        p.error("--weights is required (or use --leaderboard)")
    name = args.name or args.weights.stem
    res = run_benchmark(load_predictor(args.weights), args.data, args.split, name, args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{name}.json").write_text(json.dumps(res, indent=2))
    md = result_markdown(res)
    (args.out / f"{name}.md").write_text(md + "\n")
    print(md)
    print(f"\nSaved {args.out / (name + '.json')}")


if __name__ == "__main__":
    main()
