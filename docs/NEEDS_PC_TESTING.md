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

## TensorRT benchmark (needs your GTX 1660 SUPER)
Only the pure helpers (letterbox preprocessing, timing loop, table) are unit-tested. The GPU code was
**never run**. I checked the TensorRT 10.16 Python bindings contain every call used
(`build_serialized_network`, `IInt8EntropyCalibrator2`, `execute_async_v3`, `set_tensor_address`,
`parse_from_file`, ...), but nothing more.
- [ ] `pip install -r requirements-bench.txt` succeeds on Windows (tensorrt-cu12 downloads libs from pypi.nvidia.com).
- [ ] `python scripts\benchmark_trt.py --check-env` reports torch CUDA, ORT `CUDAExecutionProvider` and tensorrt 10.x.
- [ ] ONNX Runtime really uses CUDA (no "fell back to CPU" warning). If the DLLs do not load, match the CUDA versions of torch and onnxruntime-gpu.
- [ ] FP16 engine builds and runs. The YOLO26 ONNX export may contain ops TensorRT does not like; if parsing fails, send the error text.
- [ ] INT8 engine builds with 200 calibration frames, runs, and `output drift` looks small.
- [ ] Results table printed and saved; paste it into the README "Your results" section.
- [ ] Same on WSL (optional).
- [ ] Output drift is only a hint: check real accuracy with `yolo val` on an INT8 export.

## Privacy blur and release gate (needs your footage)
Unit tests use synthetic images and a fake detector. The real detectors were never run.
- [ ] `python scripts\fetch_privacy_models.py` downloads the YuNet face model. I could not reach huggingface.co from the sandbox, so the file name `face_detection_yunet_2023mar.onnx` is unverified. If it 404s, open the model page and save the float `.onnx` as `models\privacy\face_detection_yunet.onnx`. Note the printed sha256.
- [ ] `cv2.FaceDetectorYN` loads it with the pinned `opencv-python-headless` (needs OpenCV 4.5.4 or newer).
- [ ] Pick a plate model (see `docs/POPIA.md` section 4). Check it loads with `cv2.dnn.readNetFromONNX` and `--dry-run` finds plates on 20 real SA frames. If your model's output layout is not one of the three supported, send me the output shape.
- [ ] Dry-run report looks sensible, then eyeball 50+ blurred frames. Tune `--face-score`, `--plate-score`, `--pad`.
- [ ] `verify_release.py` prints OK on a real release folder.

## Split and manifest (needs your labels)
- [ ] `split_dataset.py` on your real `data\frames` folder prints sensible video lists.
- [ ] `convert_labelstudio.py` now writes `images\test` and a `test:` line in `dataset.yaml`; check the Kaggle notebook still trains (it only uses train/val).
- [ ] `make_manifest.py data\yolo` runs on real labels. Rare classes (donkey_cart, pothole) may show up as errors until you film more.

## Release folder and Hugging Face upload (needs your data and your account)
- [ ] `python scripts\build_release.py ...` (no `--upload`) builds `release\` from your real `data\yolo` and `data\blurred`, and ends with "Release folder ready and checked".
- [ ] `release\README.md` has no `TODO` text left and every fact in it (dates, camera, region) is true. I could not know them, so you pass them on the command line.
- [ ] The card renders on Hugging Face (YAML front matter accepted, tables look right). Never tested on the real site: nothing was ever uploaded from the sandbox.
- [ ] Upload: `pip install -r requirements-release.txt`, create a token at huggingface.co/settings/tokens with *write* access, then in PowerShell `$env:HF_TOKEN = "hf_..."` and re-run with `--upload --i-checked-samples`. It makes a **private** dataset repo first; make it public in the HF settings only after you looked at it.
- [ ] Fill in the dataset-card sentence about the takedown email with a mailbox you really read.

## Model benchmark on the test split (needs your labels and weights)
Only the metric code, decoding and reporting are unit-tested (fake dataset, fake predictors). No real model was run.
- [ ] `pip install onnxruntime` then `python scripts\benchmark_models.py --weights models\best.onnx --data data\yolo` runs on your Kaggle-trained ONNX. If it errors about output shape, send me the shape printed by `onnxruntime`. Supported: `(1,4+nc,N)`, `(1,N,4+nc)` and end-to-end `(1,N,6)`.
- [ ] Same with `models\best.pt` (needs `pip install ultralytics`).
- [ ] mAP50 is in the same ballpark as `yolo val ... split=test` (within about 0.01-0.03). A big gap means a decoding bug; tell me.
- [ ] With `onnxruntime-gpu` the Runtime column says `CUDAExecutionProvider`.
- [ ] Commit your first real `results\*.json` and rebuild `results\LEADERBOARD.md`.

## openpilot study lesson (needs internet and your weights)
Written without access to comma's servers. Only the pure helpers (route names, segment slices, size cap,
.env flag, summary table) are unit-tested; no real route was ever fetched.
- [ ] `python scripts\openpilot_route_size.py "a2a0ccea32023010|2023-07-27--13-01-19" --segments 0:3` prints sizes and a total. If it says `Could not read the file list`, the files endpoint in `roadscene/openpilot_study.py` (`FILES_API`) is wrong or the route is private: tell me the error text.
- [ ] The printed total really is under 500 MB for 3 segments, and `--download` creates `data\openpilot\<route>\0_qcamera.ts`.
- [ ] `python scripts\yolo_on_route.py ... --weights models\best.onnx` prints `Running on CPUExecutionProvider`, writes the boxed video, and OpenCV can open the `.ts` (otherwise convert with ffmpeg).
- [ ] With `ROADSCENE_GPU=1` in `.env` it prints a GPU temperature and runs on `CUDAExecutionProvider`; with the GPU hot (80 C or more) it refuses.
- [ ] Check the lesson's facts: does `replay --demo` exist in the build you get, and is the old-wiki size table (qlog ~1 MB, qcamera ~12 MB per minute) still about right? Fix `docs/OPENPILOT_LESSON.md` if not.
- [ ] Optional Part 5 (openpilot install in WSL): measure the real download and disk size before agreeing to it.
