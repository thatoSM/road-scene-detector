# Benchmark results

Each file here is one model scored on one split by `scripts/benchmark_models.py`.
`LEADERBOARD.md` is rebuilt from them (`python scripts\benchmark_models.py --leaderboard results`),
ranked by mAP50-95. **No results are checked in yet**: the maintainer has to run real models on the real
test split. Never edit numbers by hand.

## File format (`roadscene-benchmark/v1`)

```json
{
  "schema": "roadscene-benchmark/v1",
  "model":   {"name": "yolo26s-mine", "file": "best.onnx", "sha256": "...", "runtime": "CUDAExecutionProvider"},
  "dataset": {"split": "test", "images": 0, "boxes": 0},
  "metrics": {"map50": 0.0, "map50_95": 0.0, "precision": 0.0, "recall": 0.0,
              "per_class": {"taxi": {"boxes": 0, "ap50": 0.0, "ap50_95": 0.0, "precision": 0.0, "recall": 0.0}}},
  "latency_ms": {"mean": 0.0, "p50": 0.0, "p95": 0.0, "images_timed": 0, "note": "..."},
  "env": {"python": "3.12", "machine": "AMD64", "os": "Windows", "cpu": "...", "date": "YYYY-MM-DD"}
}
```
(the zeros are placeholders for the shape only). A class with no boxes in the split has `null`
metrics and is left out of the means.

## Rules for a fair comparison
1. Use the published **test** split, unchanged, and never train on it.
2. Say what hardware you ran on in the PR description (latency is only comparable on the same machine).
3. Submit the JSON the script wrote, plus the weights' public link if you can share them.
4. Precision and recall are at each class's best-F1 confidence (IoU 0.5), not a fixed threshold.
