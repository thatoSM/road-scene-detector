---
license: {{license}}
pretty_name: {{name}}
task_categories:
  - object-detection
language: []
tags:
  - object-detection
  - yolo
  - autonomous-driving
  - south-africa
  - road-scene
  - traffic
size_categories:
  - {{size_category}}
annotations_creators:
  - expert-generated
source_datasets:
  - original
---

# {{name}}

Still images from phone-camera videos of **South African roads**, labelled with bounding boxes for
six classes that general datasets handle badly: minibus taxis, bakkies, pedestrians, potholes,
robots (traffic lights) and donkey carts. Faces and number plates are blurred and image metadata is removed.

## Dataset structure

```
images/{train,val,test}/<video>_<milliseconds>.jpg
labels/{train,val,test}/<video>_<milliseconds>.txt   # YOLO format: class cx cy w h (0-1)
dataset.yaml    # for Ultralytics: yolo train data=dataset.yaml
manifest.csv    # one row per image: video, split, box counts per class, sha256
split_summary.json
_privacy.json   # what the blur step found and did, per image
```

An image with an empty label file is a deliberate *background* image (no objects).

### Classes

| id | name | definition (full rules: [labelling guide]({{guide_url}})) |
|---|---|---|
| 0 | `taxi` | Minibus taxi (Quantum/Hiace style). Not ordinary vans or buses |
| 1 | `bakkie` | Pickup truck, with or without canopy |
| 2 | `pedestrian` | Person on foot (not riders, not people inside vehicles) |
| 3 | `pothole` | Clear hole or broken-away patch in the road surface |
| 4 | `robot` | Lit signal head of a traffic light (South African word for traffic light) |
| 5 | `donkey_cart` | Donkey or horse cart: cart and animal in one box |

### Splits (by video, never by frame; seed {{seed}})

Neighbouring frames of a clip are almost identical, so whole videos go to one split only.
Boxes per class:

{{summary_table}}

`manifest.csv` lets you verify this yourself. Test labels are meant for evaluation only: please do
not train on them. A benchmark script is in the [code repository]({{repo_url}}) (`scripts/benchmark_models.py`).

## How the data was collected

- **Where and when:** {{collection}}
- **Camera:** {{camera}}
- **Method:** phone filmed from a passenger seat or windscreen mount; every 15th frame kept
  (about 2 per second at 30 fps), blurry and near-duplicate frames dropped, longest side
  reduced to 1280 px.

## Labelling

Boxes were drawn in Label Studio following the [labelling guide]({{guide_url}}) by {{annotators}}.
There was no second annotator, so there is no measured inter-annotator agreement. Expect some label noise,
especially for `pothole` (subjective) and for small or partly hidden objects, which the guide says to skip.

## Privacy

Real people and vehicles appear in the source footage. Before release:
1. Faces and number plates were detected automatically (low thresholds, so it blurs when unsure) and
   pixelated + blurred. {{blur_note}}
2. Images were re-encoded without EXIF/GPS metadata. Source videos and un-blurred frames are not published.
3. A script (`verify_release.py`) blocked the release if any image skipped the blur step.
4. Labels contain only boxes and class names.

Automatic blurring is not perfect. Small, dark, side-on or partly hidden faces and plates may remain visible.
**Do not try to recover or re-identify anyone.** This card is not legal advice; the legal considerations
the author used (South Africa's POPIA) are in the code repository's `docs/POPIA.md`.

**Takedown:** if you or something that belongs to you is identifiable in an image, email
**{{takedown}}** with the file name (or a link). We aim to reply within {{takedown_days}} working days and remove
confirmed images from the next revision. People may also complain to South Africa's Information Regulator.

## Intended use

- Training and benchmarking object detectors for South African road scenes, robotics and education.
- Studying how models trained on foreign data fail on local vehicles.

**Out of scope:** face recognition, plate reading or any identification of people or vehicles; surveillance;
tracking individuals; safety-critical decisions (the dataset is small and not validated for safety).

## Known biases and limitations

- One region{{region_note}}; roads, signage, vehicles and driving styles elsewhere in South Africa will differ.
- One phone camera, daytime only unless stated in the collection notes, mostly dry weather.
- Small size: rare classes (`pothole`, `donkey_cart`) have few examples; per-class AP on the test split is noisy
  (see the counts above).
- Class definitions are local ("robot", "bakkie") and the labeller's judgement shaped the borderline cases.
- Blurring may slightly hurt detection of `pedestrian` and of any object that overlaps a blurred plate region.
- Frames from the same video share lighting and scene, so results on new places will be lower than test scores.

## Ethical considerations

People were not asked for consent, which is why identifying detail is removed and a takedown process exists.
Models trained on this data should not be used to monitor individuals. Pedestrian detection can be misused;
please consider your use case.

## Licence

{{license_name}} ({{license_url}}). {{license_note}}

## Citation

```bibtex
@misc{{{cite_key}},
  title  = {{{name}}},
  author = {{{author}}},
  year   = {{{year}}},
  howpublished = {Hugging Face dataset, {{repo_id}}},
}
```
