# road-scene-detector

Teach a computer to spot the things that matter on **South African roads**:
minibus taxis, bakkies, pedestrians, potholes, robots (traffic lights) and donkey carts.

You film the road around the Vaal with your phone, label the footage yourself, train a small
YOLO model for free on Kaggle, then make it run **as fast as possible** on your own
GTX 1660 SUPER with TensorRT. This is a lessons-style roadmap project: each step is one
folder, one script and one command.

> Why a custom model? Off-the-shelf models know "car" and "truck", but not a taxi cutting across
> three lanes, a bakkie full of people, or a donkey cart. Your own labelled data fixes that.

## What you do vs what is automated

| Step | You (by hand) | Automated by this repo |
|------|---------------|------------------------|
| 1. Film | Record 5-15 min phone clips (landscape, 1080p) | - |
| 2. Extract frames | Run one command | `scripts/extract_frames.py`, `scripts/split_by_video.py` (see [docs/DATA_PLAN.md](docs/DATA_PLAN.md)) |
| 3. Label | Draw boxes in Label Studio (the slow, important part) | `labelstudio/config.xml`, [docs/LABELLING_GUIDE.md](docs/LABELLING_GUIDE.md), `scripts/convert_labelstudio.py` |
| 4. Train | Upload dataset to Kaggle, press Run | [`notebooks/train_yolo_kaggle.ipynb`](notebooks/train_yolo_kaggle.ipynb) |
| 5. Benchmark | Run on your PC | `scripts/benchmark_trt.py` |
| 6. Publish (optional) | Choose a plate model, eyeball blurred samples | `scripts/blur_frames.py`, `scripts/verify_release.py`, [docs/POPIA.md](docs/POPIA.md) |

Which parts are **not tested yet** (they need your footage or your GPU) are listed in
[docs/NEEDS_PC_TESTING.md](docs/NEEDS_PC_TESTING.md).

## The pipeline

```
phone videos -> extract_frames -> Label Studio -> convert to YOLO format
     -> Kaggle notebook (train, free GPU) -> best.onnx -> benchmark_trt (your 1660 SUPER)
```

## Step 0: set up your PC (once)

Open **PowerShell** (press the Windows key, type `powershell`, press Enter), then:

```powershell
# 1. Get the code
git clone https://github.com/thatoSM/road-scene-detector
cd road-scene-detector

# 2. Make a private Python box for this project (Python 3.12 recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install the data tools
pip install -r requirements.txt
```

If PowerShell refuses to run the activate script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

## Step 1-2: film and extract frames

Read [docs/DATA_PLAN.md](docs/DATA_PLAN.md) first (what to film, how much). Then copy your
phone videos into `data\videos\` and run:

```powershell
python scripts\extract_frames.py data\videos --out data\frames --every 15
python scripts\split_by_video.py data\frames --val-fraction 0.2
```

You get `data\frames\<video>\*.jpg` and `data\splits.json` (train/val chosen **by video** so
the validation score is honest).

## Step 3: label in Label Studio, convert to YOLO format

Follow [docs/LABELLING_GUIDE.md](docs/LABELLING_GUIDE.md): install Label Studio, paste
`labelstudio/config.xml`, draw boxes, export as **JSON**, then:

```powershell
python scripts\convert_labelstudio.py data\labels\export.json
```

This makes `data\yolo\` (images, labels, `dataset.yaml`) ready to zip and upload to Kaggle.

## Step 4: train on Kaggle (free GPU)

1. Zip `data\yolo` and upload it at kaggle.com > Datasets > New Dataset (set **Private**).
2. kaggle.com > Code > New Notebook > File > **Import Notebook** > upload
   `notebooks/train_yolo_kaggle.ipynb`.
3. Right sidebar: **Add Input** (your dataset), **Accelerator = GPU P100 or T4**, **Internet = On**
   (Kaggle asks for phone verification once).
4. **Run All**, then *Save Version* and download `export/best.onnx` from the Output tab into `models\`.

Models: **YOLO26** from Ultralytics (`yolo26n.pt` nano, `yolo26s.pt` small, the notebook default).
The notebook prints mAP50 / mAP50-95 overall and per class. Remember the AGPL-3.0 licence note above.

## Step 5: benchmark on your GTX 1660 SUPER

Goal: compare **ONNX Runtime (FP32)**, **TensorRT FP16** and **TensorRT INT8** on your own card.
Put `best.onnx` (from Kaggle) in `models\`.

### 5a. Install (Windows, PowerShell, venv active)
```powershell
nvidia-smi                       # shows your driver; update it from nvidia.com/drivers if it is old
```
1. Go to https://pytorch.org/get-started/locally/, choose *Windows / Pip / CUDA 12.x* and run the
   command it shows (it contains an `--index-url ...cu12x` part). This installs torch with GPU support.
2. Then:
```powershell
pip install -r requirements-bench.txt
python scripts\benchmark_trt.py --check-env
```
`--check-env` prints your torch, ONNX Runtime and TensorRT versions and tells you what is missing.
All three must be the **CUDA 12** builds. `requirements-bench.txt` pins `tensorrt-cu12` below version 11
because TensorRT 11 removed the INT8 calibrator API this script uses.

### 5b. Run
```powershell
python scripts\benchmark_trt.py --onnx models\best.onnx --images data\yolo\images\val
```
The first run **builds the engines**: FP16 takes about a minute, INT8 several. They are cached as
`models\best.fp16.engine` / `best.int8.engine`. Engines are tied to your GPU and TensorRT version, so
never share them. Add `--rebuild` after exporting a new `best.onnx`. For fair numbers, plug in the PC
and close games and browsers.

You get a table like this (numbers below are made up to show the shape, yours will differ):

| Backend | Mean ms | p50 ms | p95 ms | FPS | Speed-up |
|---|---|---|---|---|---|
| ONNX Runtime FP32 (CUDA) | 9.00 | 8.90 | 9.80 | 111.1 | 1.00x |
| TensorRT FP16 | 5.00 | 4.90 | 5.50 | 200.0 | 1.80x |
| TensorRT INT8 | 4.50 | 4.40 | 5.00 | 222.2 | 2.00x |

It is also saved to `models\benchmark_results.md`.

**Read the numbers honestly:**
- The 1660 SUPER (Turing, *GTX* series) has **no tensor cores**, the hardware that makes FP16/INT8
  fast on RTX cards. Expect a modest FP16 gain, and INT8 may be no faster than FP16.
- INT8 needs a **calibration set** (`--n-calib 200` frames from `--images`, ideally frames not in
  validation). Bad calibration frames give a less accurate model. The script prints "output drift"
  vs FP32 as a rough hint; the real check is accuracy: export a version and run `yolo val`.
- Timing includes copying the frame to the GPU and back, but not decoding the image or drawing boxes.

### 5c. Using WSL (Ubuntu) instead
Same steps inside the Ubuntu terminal. Do **not** install an NVIDIA driver inside WSL: the Windows
driver is shared. Check with `nvidia-smi` in WSL. Use `source .venv/bin/activate` and forward slashes.
Install torch from pytorch.org (Linux / Pip / CUDA 12.x), then `pip install -r requirements-bench.txt`.
If `pip install tensorrt-cu12` fails to fetch the NVIDIA libraries (it downloads from pypi.nvidia.com),
install TensorRT 10.x from NVIDIA's download page for your OS and CUDA version and follow their Python wheel steps.

## Step 6-7: publish the dataset (optional)

Read [docs/POPIA.md](docs/POPIA.md) and [docs/LICENSING.md](docs/LICENSING.md) first.

```powershell
python scripts\make_manifest.py data\yolo
python scripts\build_release.py --repo-id YOURNAME/road-scene-za --author "Your Name" `
  --takedown-email you@example.com --collection "Vaal Triangle, Dec 2026" --camera "Phone model, 1080p"
```
That builds `release\` and checks it but **uploads nothing**. Upload only with `--upload --i-checked-samples`.

## Step 8: benchmark any model on the test split

Anyone (you or other people with the published dataset) can score a model the same way.
Needs the `test` split (`data\yolo\images\test`, or the downloaded dataset). `pip install onnxruntime`
(or `onnxruntime-gpu`) for `.onnx`, `pip install ultralytics` for `.pt`.

```powershell
python scripts\benchmark_models.py --weights models\best.onnx --data data\yolo --name yolo26s-mine
python scripts\benchmark_models.py --leaderboard results
```
You get mAP50, mAP50-95, per-class AP, precision, recall and latency as a Markdown table
plus `results\<name>.json`. Format and how to add your result: [results/README.md](results/README.md).
One evaluator scores every model, so numbers are comparable (they can differ a little from
Ultralytics' own `yolo val`).

## Step 9: study openpilot (optional lesson)

Read [docs/OPENPILOT_LESSON.md](docs/OPENPILOT_LESSON.md): how openpilot's driving model and replay tools
work, and how it differs from your YOLO model. The hands-on part checks a public sample route's size
(refuses over 500 MB), then runs your detector on its video on the **CPU** (GPU only with `ROADSCENE_GPU=1` in `.env`):

```powershell
python scripts\openpilot_route_size.py "a2a0ccea32023010|2023-07-27--13-01-19" --segments 0:3
python scripts\openpilot_route_size.py "a2a0ccea32023010|2023-07-27--13-01-19" --segments 0:3 --download
python scripts\yolo_on_route.py data\openpilot\<route>\0_qcamera.ts --weights models\best.onnx
```
Everything downloads into `data\openpilot\`: delete that folder to get the space back.
Ideas that are not free or need hardware are in [BACKLOG.md](BACKLOG.md).

## Your results

Paste your table here after running step 5, with the date and your model (`yolo26s` or `yolo26n`).

## Folder map

| Folder | What lives there |
|--------|------------------|
| `labelstudio/` | The Label Studio interface config (XML) |
| `data/` | Your videos, frames and labels. **Git ignores it**, so nothing private is uploaded |
| `scripts/` | Command-line tools, one per pipeline step |
| `notebooks/` | The Kaggle training notebook |
| `models/` | Trained weights (`.pt`, `.onnx`) and TensorRT engines. Also git-ignored |
| `docs/` | Guides: labelling, POPIA, licensing, testing notes |
| `roadscene/` | Shared Python code. `classes.py` is the single list of classes |
| `tests/` | Automatic tests (run in CI on every pull request) |

## The six classes

| # | Name | What it is |
|---|------|------------|
| 0 | `taxi` | Minibus taxi |
| 1 | `bakkie` | Pickup truck |
| 2 | `pedestrian` | Person on foot |
| 3 | `pothole` | Hole in the road surface |
| 4 | `robot` | Traffic light |
| 5 | `donkey_cart` | Donkey/horse cart |

The order is defined once in `roadscene/classes.py`. Never reorder it after you start labelling.

## Licence note (read before you share anything)

Training uses [Ultralytics YOLO](https://docs.ultralytics.com/models/yolo26/), which is licensed
**AGPL-3.0** (a commercial Enterprise licence also exists). Fine for learning and a public
portfolio repo, but if you ever ship a model built this way inside a closed-source product you
need the Enterprise licence. Your own footage and labels belong to you.

## Developing

```powershell
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

CI runs exactly those two commands on every pull request.
