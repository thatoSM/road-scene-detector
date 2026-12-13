# Labelling guide (South African road scenes)

Good labels beat a fancy model. The goal is to be **consistent**: label the same kind of thing
the same way on frame 1 and frame 2,000. When unsure, pick a rule from this page and stick to it.

## 1. Set up Label Studio (once, free)

Label Studio is heavy, so give it its own Python box. In PowerShell, from the repo folder:

```powershell
python -m venv .venv-ls
.\.venv-ls\Scripts\Activate.ps1
pip install label-studio

# Let Label Studio read your frames straight from disk (no uploading):
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = (Get-Location).Path
label-studio start
```

A browser tab opens at http://localhost:8080. Create an account (stays on your PC).

1. **Create Project**, name it `road-scene`.
2. **Labeling Setup > Custom template > Code**, paste everything from `labelstudio/config.xml`, Save.
3. **Settings > Cloud Storage > Add Source Storage > Local Files**. For *Absolute local path* type
   the full path to your `data\frames` folder (it must sit inside the document root set above).
   Tick **Scan all sub-folders**, then **Save & Sync**. Your frames appear as tasks.

> The document-root variables come from the Label Studio docs, which show Windows `cmd` syntax;
> the PowerShell lines above are the equivalent and have not been run on your machine yet.

Hotkeys: press **1-6** to pick a class, drag a box, press **Ctrl+Enter** to submit and go to the next image.

## 2. The six classes

| Key | Class | Label it when | Do NOT label |
|-----|-------|---------------|--------------|
| 1 | `taxi` | Minibus taxi (Quantum/Hiace style) | Ordinary vans, buses, Gautrain/Rea Vaya style buses |
| 2 | `bakkie` | Pickup trucks (single/double cab, with or without a canopy) | SUVs, hatchbacks, trucks with big cargo bodies |
| 3 | `pedestrian` | Any person on foot, incl. children, hawkers, people standing at the roadside | People inside or riding on vehicles, cyclists |
| 4 | `pothole` | A clear hole or broken-away patch in the road surface | Cracks, faded patches, manhole covers, puddles you cannot see the edge of |
| 5 | `robot` | The lit signal head of a traffic light | The pole, the pedestrian-crossing signal, signals facing other roads |
| 6 | `donkey_cart` | Donkey or horse cart: the cart **and** the animal in **one** box | A lone animal not pulling a cart |

If something is borderline (a van that might be a taxi), ask: "Would I want my robot car to treat
this as a taxi?" If still unsure, **skip that object** rather than guess.

## 3. Drawing the box

1. **Tight**: edges touch the object, no big gaps.
2. **Whole object**: include the full vehicle even if part is hidden behind another one (estimate the hidden part).
3. **Cut off by the image edge**: draw the box to the edge.
4. **Hidden more than about 70%**: don't label it.
5. **Too small to recognise** (smaller than about 20 pixels tall): don't label it.
6. **Crowds**: box each person you can separate. If the crowd is a solid blob (taxi rank at 17:00),
   skip the whole image instead of half-labelling it: half-labelled images teach the model that
   unlabelled people are "background".
7. **Nothing in the picture?** Press **Submit** with no boxes. That is valuable: it teaches the
   model that empty road is empty. **Skip** means "I did not look" and the converter ignores it.

## 4. Edge cases

- **People on the back of a bakkie**: one `bakkie` box, no `pedestrian` boxes for them.
- **Taxi with its door open and people stepping out**: the taxi is one box; people who are on the ground are pedestrians.
- **Robot that is dark (load shedding)**: still label it, the signal head is still there.
- **Two robots on one pole facing your lane**: two boxes.
- **Potholes full of water**: label only if you can see the edge of a hole. Otherwise leave it, and make sure some such frames are submitted with no box.
- **Shadows and tar patches** look like potholes. When in doubt, no box.
- **Cyclists, motorbikes, trucks, buses, cars**: not in this version. Leave them unlabelled. (Adding a class later: append to the *end* of `roadscene/classes.py` and the XML.)

## 5. Privacy (read before you share)

Your footage contains faces and number plates of people who did not agree to be filmed.
- Keep frames and the Kaggle dataset **private**. Do not post them or commit them (`data/` is git-ignored).
- If you want to publish sample frames in a portfolio, **blur every face and number plate first**
  (e.g. with a free editor such as Paint.NET or GIMP) and check each image by eye.
- Do not film inside private property or children's schools.

## 6. Export and convert

When you have labelled a decent batch:

1. In Label Studio open the project > **Export** > choose **JSON** (the plain "JSON", not "JSON-MIN", not "YOLO") > Export.
2. Save the file as `data\labels\export.json`.
3. Convert:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\convert_labelstudio.py data\labels\export.json
```

You get `data\yolo\images\{train,val}`, `data\yolo\labels\{train,val}` and `data\yolo\dataset.yaml`.
The script prints boxes per class and warns about classes with fewer than 150 boxes.

Then zip `data\yolo` (right-click > Compress to ZIP) and upload it to Kaggle as a **private** dataset
(next step: the training notebook).

### Self-check before you train
- [ ] Open 10 random labelled frames. Do the boxes sit tightly on objects?
- [ ] Does each class have 150+ boxes (the script tells you)?
- [ ] Are `train` and `val` both non-empty and from different videos?
