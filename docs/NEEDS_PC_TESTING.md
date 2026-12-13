# What is NOT tested yet

This project was written in a cloud sandbox with no GPU and no real road footage.
Automatic tests cover the pure-Python parts. Everything below must be run by you on your PC.
Tick the box and note any problem when you have tried it.

(Each pull request adds its own items here.)

## Frame extraction
- [ ] `extract_frames.py` on a real phone video (.mp4/.mov, H.264/HEVC). Tests only used a synthetic MJPG clip. Check phone videos shot in portrait come out the right way up.
- [ ] Default thresholds (`--blur-threshold 60`, `--dup-threshold 4`) keep sensible frames on your footage. Tune them if not.

- [ ] Step 0 setup commands in the README work on your Windows PC.

## Labelling
- [ ] `pip install label-studio` works in a fresh venv, and `label-studio start` opens at localhost:8080.
- [ ] The PowerShell env-var lines (local files serving) let Label Studio show your frames. The Label Studio docs only show Windows `cmd` syntax; the PowerShell version is untested.
- [ ] `labelstudio/config.xml` loads (Settings > Labeling Interface > Code) and hotkeys 1-6 work.
- [ ] A real Label Studio **JSON** export converts with `convert_labelstudio.py`. Tests use a hand-built export that follows the documented format, not a real one.
- [ ] Image paths in a real export (`/data/local-files/?d=...`) resolve to your frames. If many show "missing on disk", send the first task of your export.

## Kaggle training (needs your Kaggle account, phone-verified for GPU + Internet)
- [ ] The notebook runs top to bottom on a Kaggle GPU. It was **never executed**: only checked that every cell is valid Python and uses Ultralytics 8.4 APIs (`train`, `val`, `box.maps`, `export`) I confirmed in the package source.
- [ ] Your zipped `data\yolo` shows up under `/kaggle/input` and the dataset cell finds `dataset.yaml`.
- [ ] `yolo26s.pt` downloads (needs Internet = On). If your Ultralytics version lacks it, set `MODEL = "yolo11s.pt"`.
- [ ] If CUDA runs out of memory lower `BATCH` to 8.
- [ ] `export/best.onnx` downloads from the Output tab and loads in the benchmark step.
