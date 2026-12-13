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
| 5. Benchmark | Run on your PC | `scripts/benchmark_trt.py` (PR 5) |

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

## Folder map

| Folder | What lives there |
|--------|------------------|
| `labelstudio/` | The Label Studio interface config (XML) |
| `data/` | Your videos, frames and labels. **Git ignores it**, so nothing private is uploaded |
| `scripts/` | Command-line tools, one per pipeline step |
| `notebooks/` | The Kaggle training notebook |
| `models/` | Trained weights (`.pt`, `.onnx`) and TensorRT engines. Also git-ignored |
| `docs/` | Guides: labelling, testing notes |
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
