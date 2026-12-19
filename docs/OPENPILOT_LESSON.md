# Lesson: how openpilot drives, and how it compares with your YOLO model

[openpilot](https://github.com/commaai/openpilot) (MIT licence, free) is an open-source driver-assistance
system. It is a good thing to study next to your own project because it solves a **different** problem from
yours with a similar kind of tool (a neural network watching a camera). By the end you will know how its
driving model and its replay tools work, and you will have run **your** detector on openpilot's camera video.

> **Honest status.** This lesson was written in a cloud sandbox that could not reach comma's servers
> (`api.comma.ai`, its data storage) or its documentation host in full. So the facts below come from comma's
> public docs/blog (linked) and are marked **[verified from docs]** or **[unverified]**. Nothing here
> was run against a real route. The PC checklist is in [NEEDS_PC_TESTING.md](NEEDS_PC_TESTING.md).

## House rules for this lesson (read first)

- **Free only.** openpilot, its replay tools and its public routes cost nothing. You do **not** need a comma device.
- **Download cap: 500 MB.** The script below checks the size first and refuses to download more than 500 MB.
  Above that, stop and decide yourself. Your disk has only ~13 GB free.
- **One deletable folder:** everything lands in `data\openpilot\`. Delete it to get the space back.
- **Offline-first:** the study parts (reading below, running YOLO on a video you already have) work with Wi-Fi off.
  Only "find and download a route" needs internet. Without it, use any phone clip of yours instead of a route.
- **CPU by default.** Your GTX 1660 SUPER is used only if you put `ROADSCENE_GPU=1` in `.env`. With the GPU on,
  the script reads `nvidia-smi` and refuses to start at 80 C or above.

## Part 1: how the openpilot driving model works

### 1.1 What it is trying to do
Your YOLO model answers *"what objects are in this picture and where?"* (a **perception** model). openpilot's
model answers *"where should the car go in the next few seconds?"* (a **driving** model). It looks at the road
cameras and outputs a **path** the car should follow, plus helper outputs for the screen.

### 1.2 Two generations, so don't mix them up
| | Old design (e.g. 0.6.x, 2019-2020) | New design (0.11, 2026) |
|---|---|---|
| Source | [Decoding the driving model](https://medium.com/@chengyao.shen/decoding-comma-ai-openpilot-the-driving-model-a1ad3b4a3612) (a third party reading the 0.6.4 code) | [comma's 0.11 release post](https://blog.comma.ai/011release/) |
| Shape | One CNN + a GRU-like recurrent layer carrying memory between frames | A **world model** is trained first on unlabeled fleet video; a **small driving policy** is then trained on what the world model imagines |
| Outputs | Drivable path (1x384 numbers), left and right lane (1x385 each), lead car (1x58); also a 1x8 "desire" input that was all zeros in that version | Policy = "a small transformer with 2 seconds of context at 5 frames per second". A separate FastViT predicts **lane lines, road edges and lead cars**, used only for visualisation (apart from a lead-car fallback) |
| Status | Historical. Useful to see the idea. | Current as of the post. |

Everything in that table is **[verified from docs]**: I read those two pages. What I could **not** verify
from the sandbox: exact input tensor shapes for the *shipped* policy, its parameter count (the post gives none),
and which runtime runs it on the device. The blog does give numbers for the *training-side* world model
(e.g. it compresses two 3x128x256 camera views into a 32x16x32 latent), but that model is a big training tool,
not what runs in the car. Do not confuse the two.

### 1.3 The idea in plain words
1. **Cameras in, small images.** openpilot does not feed 1080p frames to the network. It shrinks them hard
   (the 128x256 figure above shows the order of magnitude). Small images are why it can run on a phone-class chip.
2. **Memory.** The network sees a short history (2 s at 5 fps in the new policy) instead of one frame,
   because a single frame cannot tell you whether the car in front is braking.
3. **Output = a plan, not boxes.** The planner and controller turn the predicted path into steering and speed.
4. **Everything is logged.** Every message between openpilot's processes is written down, which is what makes
   *replay* possible (next part).

## Part 2: the replay tools

### 2.1 What gets recorded **[verified from docs: loggerd]**
openpilot records a drive (a **route**) in **one-minute segments**. Per segment:

| File | What it is | Size (per minute) |
|---|---|---|
| `rlog.bz2` | **All** messages between openpilot processes (capnp, bzip2) | ~3 MB (old wiki, **[unverified]** today) |
| `qlog.bz2` | A **decimated** subset of rlog, small | ~1 MB (old wiki) |
| `fcamera.hevc` | Road camera, full quality (H.265) | ~76 MB (old wiki) |
| `ecamera.hevc` | Wide road camera | ~76 MB |
| `dcamera.hevc` | Driver camera | ~76 MB. **Skip it: it films a person.** |
| `qcamera.ts` | Low-res H.264 road video (what comma connect shows) | ~12 MB (old wiki) |

The size column comes from an old community wiki, not from current docs, so **treat it as a guess**: that is
exactly why the script in Part 3 measures sizes for real. Rule of thumb from those numbers: 3 segments of
qlog + qcamera is a few tens of MB; the same 3 segments with full cameras would be ~230 MB per camera.

**Privacy rule (project rule: no tracking of individuals).** Use only routes comma publishes as public samples
(the demo route in the openpilot docs). Never download the driver camera. Never try to identify the driver or
the car's owner from a route. Your own YOLO output here counts objects, nothing more.

### 2.2 Route names and selecting segments **[verified from docs: tools/lib]**
A route looks like `a2a0ccea32023010|2023-07-27--13-01-19` (device id | start time; this is the example in
comma's docs). Suffixes pick segments the way Python slices do: `/4` the 4th, `/4:6` the 4th and 5th,
`/:5` the first five, `/-1` the last. `/q` loads qlogs, `/r` loads rlogs.
`roadscene/openpilot_study.py` implements the same rules so you can test the idea offline.

### 2.3 Reading logs in Python
openpilot ships `LogReader` (logs) and `FrameReader` (video) in its `tools/lib`, so you can iterate over
messages and filter by type, e.g. `carState`. The `modelV2` messages are the driving model's own output, which
is what you would compare with your detections. **[unverified]** the exact import path moved between versions
and I could not open the source; check `tools/README.md` in your checkout, whose directory list says
`lib/` is "libraries to support the tools and reading openpilot logs".

### 2.4 The `replay` program
`replay` is a C++ program that **replays all the messages logged while running openpilot** so the openpilot UI
(or your own tool) behaves as if it were driving that route. From comma's docs **[verified from docs, but that
page looks older than the repo]**: `replay <route>`, `replay --demo`, flags `-s <seconds>` (start offset),
`-a/--allow` and `-b/--block` (which services to send), `--dcam`/`--ecam` (extra cameras).
The repo's `tools/README.md` lists it under `tools/replay/`; the docs page says `selfdrive/ui/replay/`. Use
whatever `scons -u` actually builds in your checkout and `replay --help`.

**Where it runs:** Linux (and mostly macOS). On Windows comma recommends **WSL 2 with Ubuntu 24.04**
(`tools/README.md`, **[verified]**). The replay UI needs a GUI, which WSL 2 supports (WSLg).

**Cost warning (ask first):** `tools/op.sh setup` installs system packages and a Python environment, and
`scons -u` builds the project. I could not measure the size, and it is very likely more than 500 MB and a long
build. Per the rules this is an **ask-first step**: do Part 3 and 4 (cheap) before deciding whether you want Part 5.

## Part 3: check the size, then fetch a tiny sample

You need Python set up as in the README (venv active). Wi-Fi on for this step only.

**Step 1.** Pick a route. Start with the one in comma's docs: `a2a0ccea32023010|2023-07-27--13-01-19`.
(The `|` must be inside quotes in PowerShell.)

**Step 2.** Ask the size of the first 3 minutes without downloading anything:
```powershell
python scripts\openpilot_route_size.py "a2a0ccea32023010|2023-07-27--13-01-19" --segments 0:3
```
You should see one line per file with its size in MB, then `Total: ... MB`, then either
`Under the cap...` or `NOT downloading...`.

**Step 3 (only if it said "Under the cap").** Download:
```powershell
python scripts\openpilot_route_size.py "a2a0ccea32023010|2023-07-27--13-01-19" --segments 0:3 --download
```
Files appear in `data\openpilot\<route>\` as `0_qlog.bz2`, `0_qcamera.ts`, and so on.

### If the size check fails
The script uses the same files endpoint as openpilot's own tools **[unverified: never reached from the
sandbox]**. If it prints `Could not read the file list`:
- Routes can be private; only a public sample route works without signing in.
- The endpoint may have changed. Do **not** hunt for another source. Instead use any clip of your own
  (a phone video or one of your Vaal clips), skip to Part 4 and use that video path.
- If the total is over 500 MB or a size is unknown the script exits with code 2 and downloads nothing. Choose fewer
  segments, or ask yourself whether you really want the bigger download.

## Part 4: run YOUR detector on openpilot's video (CPU)

You need `models\best.onnx` from your Kaggle training and `pip install onnxruntime`.
```powershell
pip install onnxruntime
python scripts\yolo_on_route.py data\openpilot\<route>\0_qcamera.ts --weights models\best.onnx
```
Replace `<route>` with the folder name you saw (tip: press Tab to auto-complete it).

You should see `Running on CPUExecutionProvider`, then a table with one row per class, e.g.
`| pedestrian | 12 | 9 | 7% |`, a `ms/frame` figure, and the path of an output video with boxes drawn.
Open that video and **watch it**. Questions to answer in your own notes:

1. Which classes fire at all on a (probably US or European) route? You should expect `taxi`, `donkey_cart` and
   `pothole` to be rare or wrong, because your training data is South African and openpilot's sample is not.
   That is a *domain shift* lesson, not a bug.
2. Does `robot` (traffic light) work at the low `qcamera` resolution?
3. Mean ms/frame on CPU. Real-time at 20 fps needs under 50 ms; at `--every 2` you only need ~100 ms.

If OpenCV cannot open `.ts`, convert it once: `ffmpeg -i in.ts -c:v libx264 out.mp4` (ffmpeg is free).

### Using the GPU (opt-in)
Create a file named `.env` (git ignores it) in the project folder containing one line: `ROADSCENE_GPU=1`.
Needs the `onnxruntime-gpu` setup from README step 5. The script prints the GPU temperature and **refuses to
run at 80 C or above**. Your airflow-limited case is the reason: let it cool, then retry. Remove the line to go
back to CPU.

## Part 5 (optional, ask first): run openpilot's own replay

Only do this if you want to see openpilot's UI draw its path on the route. It is a big install, so:
1. Check free space: `Get-PSDrive C` (keep at least 5 GB free after the install).
2. Decide where openpilot lives. WSL stores its files in a virtual disk on C:. Put your sample in the same
   deletable place if you can.
3. In **WSL Ubuntu** (not PowerShell), following comma's `tools/README.md`:
   ```bash
   git clone https://github.com/commaai/openpilot.git
   cd openpilot
   tools/op.sh setup
   source .venv/bin/activate
   scons -u
   ```
4. Find the built `replay` and run `./replay --demo` (or `./replay "<route>"`), then the UI.

I could not run any of this, so: the sizes, the build time, and whether the demo route still works are all
**unknown**. If `tools/op.sh setup` wants to download more than 500 MB, stop and ask yourself first; there is
nothing in this lesson that depends on it.

## Part 6: openpilot vs your YOLO pipeline

| | Your YOLO pipeline | openpilot driving model |
|---|---|---|
| Question | What objects, where, in this frame? | Where should the car go next? |
| Output | Boxes + class + score, 6 SA classes | A path (plus lane lines, road edges, leads) |
| Training signal | Boxes **you** labelled by hand | Fleet driving data; no human box labels for the policy |
| Memory | One frame at a time | A short history of frames |
| Input size | 640 px letterboxed | Much smaller, low resolution cameras (order of 128x256, see 1.2) |
| Where it runs | Your PC (CPU, or the GPU if you opt in) | A phone-class chip in the car |
| Knows about | taxi, bakkie, pedestrian, pothole, robot, donkey cart | Roads in the data it was trained on. SA specifics unknown **[unverified]** |
| How you check it | mAP on a labelled test split (`benchmark_models.py`) | Driving quality; there is no box mAP to compare |

**What you can honestly compare:** latency (ms/frame on your PC for YOLO versus whatever openpilot's model
needs, if you do Part 5), and behaviour on the same video (what each one "pays attention to"). **What you cannot
compare:** accuracy. They do not predict the same thing, so there is no shared metric. Anyone who prints one
number to say "openpilot is X% better than YOLO" is comparing apples with taxis.

**An idea worth stealing:** the openpilot team logs everything and replays it to test changes without driving.
Your equivalent is `scripts\benchmark_models.py` on a fixed test split. Same habit, different scale.

## Take-away questions (answer in your notes)
1. Why does openpilot downscale frames so much, and what does your YOLO pipeline lose or gain by using 640 px?
2. Why is a short history of frames more useful to a driving model than to your detector?
3. Your model says nothing on the sample route for `donkey_cart`. Is that a bug or a correct result? How would
   you tell the difference?

## Sources
- [openpilot repository](https://github.com/commaai/openpilot) and its [tools/README.md](https://github.com/commaai/openpilot/blob/master/tools/README.md)
- [Replay driving data (docs)](https://docs.comma.ai/tools/replay/README.html)
- [Logs and segments (loggerd docs)](https://docs.comma.ai/system/loggerd/README.html)
- [tools/lib: Route, LogReader, FrameReader (docs)](https://docs.comma.ai/tools/lib/README.html)
- [openpilot 0.11 release post](https://blog.comma.ai/011release/)
- [Decoding the driving model (0.6.4)](https://medium.com/@chengyao.shen/decoding-comma-ai-openpilot-the-driving-model-a1ad3b4a3612)
- [Video files wiki (old size figures)](https://github.com/commaai/openpilot/wiki/Video-Files)
