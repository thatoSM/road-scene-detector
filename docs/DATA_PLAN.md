# Data plan: filming the Vaal

A model is only as good as its data. This plan tells you what to film, how much, and how
to keep the data honest.

## Safety and legal first
- Film as a **passenger**, or with the phone on a dash/windscreen mount **before** you drive off.
  Never hold or fiddle with the phone while driving.
- Filming public roads is fine for personal learning. Do not publish clips with readable
  number plates or identifiable faces (see the privacy section of `LABELLING_GUIDE.md`).

## How to film
- **Landscape**, 1080p, 30 fps. Turn on video stabilisation if your phone has it.
- Lens clean. Keep the horizon roughly in the middle of the frame.
- 5-15 minute clips. Many different clips beat one long clip.
- Name clips by place and date, e.g. `vanderbijlpark_morning_2026-12-20.mp4`. The name becomes
  part of every frame filename.

## What to capture (variety is everything)
| Variety | Examples |
|---------|----------|
| Place | Town centre, taxi rank, township street, N1/R59 edge, gravel roads |
| Light | Morning, midday glare, late afternoon, overcast (night later, if you want) |
| Weather | Dry, after rain (puddles look like potholes: great hard examples) |
| Traffic | Quiet, rush hour, taxis loading at a rank |
| Rare classes | **Donkey carts** and **potholes** are rare. Go looking for them on purpose |

## How much?
A first useful model needs roughly **150-300 boxes per class**. Rare classes are the bottleneck.
- Target: **1,500-3,000 labelled frames** across at least **10 different videos**.
- Start small: label 200 frames, train, look at the mistakes, then film what is missing.

## The workflow

```powershell
# put your videos in data\videos\
python scripts\extract_frames.py data\videos --out data\frames --every 15
python scripts\split_by_video.py data\frames --val-fraction 0.2
```

What the extractor does for you:
1. Keeps every Nth frame (`--every 15` = 2 frames per second at 30 fps).
2. Drops **blurry** frames (variance of the Laplacian below `--blur-threshold`).
3. Drops **near-duplicates**, e.g. when you are stopped at a robot.
4. Resizes to `--max-width` (default 1280) to save disk and labelling time.
5. Names files `<video>_<milliseconds>.jpg`.

If it throws away too much or too little, change `--blur-threshold` (try 30 to 120) and
`--dup-threshold`. Look at a few saved frames to decide.

## Why the split is by video, not by frame
Frames from the same clip are nearly identical. If some land in training and the next one in
validation, the model "cheats" and your score looks great but means nothing.
`split_by_video.py` puts **whole videos** on one side. It writes `data/splits.json`.
You need at least 2 videos, and in practice 10 or more for a sensible 80/20 split.

## Folder layout you will end up with
```
data/
  videos/        your raw phone clips (never committed)
  frames/        one folder per video, full of .jpg files
  splits.json    which videos are train / val
  labels/        Label Studio export (added in the next step)
```

## Train / val / test (for publishing and fair comparison)

Use the 3-way split once you have at least 3 videos (aim for 10+):

```powershell
python scripts\split_dataset.py data\frames --seed 0      # 70/15/15 by VIDEO, writes data\splits.json
# ...label, then convert_labelstudio.py as before (it now also writes images\test)...
python scripts\make_manifest.py data\yolo                 # manifest.csv + leakage / empty-class checks
```

- **Train** teaches the model. **Val** is for choosing settings while you train. **Test** is
  touched only at the end and is what other people compare against. Never train on it.
- Split by video, never by frame (neighbouring frames are near-identical).
- Keep `--seed` fixed. If `make_manifest.py` says a class has 0 boxes in val/test (donkey carts and
  potholes are rare), film more of that class in *new* videos; do not move single frames between splits.
