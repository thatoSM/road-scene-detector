# Publishing road footage under POPIA (South Africa)

> **This is not legal advice.** It is a practical checklist written by a developer's assistant.
> POPIA is the Protection of Personal Information Act 4 of 2013. Before you publish a dataset
> made from real footage, read the Act's summary on the Information Regulator's site
> (inforegulator.org.za) and, if you can, ask a lawyer or your university's research office.
> Section numbers below are pointers to look up, not a legal opinion.

## 1. What personal information is in road footage?

| What | Why it counts | What this repo does about it |
|---|---|---|
| **Faces** of pedestrians, drivers, passengers | Identifies a natural person | Blurred by `blur_frames.py` (YuNet) |
| **Number plates** | Links to a vehicle owner via eNaTIS | Blurred by `blur_frames.py` (plate model you choose) |
| **GPS location + time** in EXIF or video metadata | Shows where a person was and when | Blurred copies are re-encoded **without metadata**; `verify_release.py` fails if EXIF remains |
| **Distinctive people / vehicles**: unique clothing, taxi with a name or phone number painted on, a school uniform, a house number | Can identify someone without a face | NOT automatic. Eyeball a sample; delete or blur by hand |
| **Children** | Extra care: POPIA treats a child's information as special personal information | Delete frames where a child is the clear subject; do not film outside schools |
| **Bystanders in private spaces** (yards, windows, driveways) | Reasonable expectation of privacy | Do not film into private property; delete such frames |
| **Audio** in the original videos | Voices, conversations | Videos are never published. Only still frames are |

The original videos and un-blurred frames **never leave your PC**.

## 2. Lawful basis, minimisation, purpose

Write these down in your dataset card; they are the questions a regulator would ask.

- **Purpose:** training and benchmarking object detectors for road safety / robotics research.
  State it narrowly (POPIA's purpose-specification condition).
- **Lawful basis:** you will likely rely on *legitimate interests* (the section 11 grounds) and/or the
  provisions for research. Which one applies to you depends on your situation, and that is exactly
  the part to check with someone qualified. Consent from every passer-by is not practical.
- **Minimisation:** collect only what the model needs. We keep about 2 frames per second, drop
  duplicates, downscale to 1280 px, and strip metadata. Labels contain boxes and class names only:
  no person identities, no plate text.
- **Security** while you hold originals: keep them on an encrypted disk (BitLocker), do not sync
  them to a public cloud folder, and delete originals when the project no longer needs them.
- **Cross-border:** Hugging Face servers are outside South Africa. Publishing an already-anonymised
  dataset is very different from publishing identifiable footage; that is the reason for the blur gate.
- **Residual risk:** automatic detectors miss things (small, dark, side-on faces; partly hidden
  plates). Blur is conservative here, but you must still check a random sample by eye.

## 3. The release workflow (what to run)

```powershell
python scripts\fetch_privacy_models.py                                    # face model, once
python scripts\blur_frames.py data\frames --dry-run --plate-model models\privacy\plate.onnx
# open data\privacy_report.json: how many faces / plates, and which images are "needs_review"
python scripts\blur_frames.py data\frames --out data\blurred --plate-model models\privacy\plate.onnx
python scripts\verify_release.py release --originals data\frames         # must print OK
```

Sample check: open at least **50 random blurred images** (or 5 %, whichever is more), plus every
image flagged `needs_review`. If you find even one visible face or readable plate, lower
`--face-score` / `--plate-score`, raise `--pad`, re-run, and sample again.

`blur_frames.py` refuses to run without a plate model unless you pass `--no-plates`, and
`verify_release.py` then blocks the release unless you also pass `--allow-no-plates`.

## 4. Choosing a plate detector (you must do this check)

No plate model is bundled, because licences on community plate detectors vary and I could not
verify them from the sandbox. Rules:

1. It must be an ONNX file with one class, in a YOLO-style output (`blur_frames.py` understands
   `(1,5,N)`, `(1,N,5)` and the end-to-end `(1,N,6)` layouts).
2. Read its **licence** on the model page. For a *published* dataset you only need the model to
   *process* images, but check the licence allows that use. Prefer Apache-2.0 / MIT.
   Avoid "non-commercial" or "research only" unless you also publish non-commercially.
3. If you train your own (Ultralytics code is AGPL-3.0, fine for a personal project, read it if you
   plan commercial use), export with `yolo export format=onnx`.
4. Test it on 20 of your own frames with `--dry-run` before trusting it. SA plates (white or
   yellow background, sometimes with a provincial badge and a green border) may not be in a model's
   training data.

Face model: OpenCV Zoo `face_detection_yunet` is MIT licensed (see its model card).

## 5. Takedown contact process (put this in your dataset card)

1. Publish a contact address (a dedicated mailbox, not your personal one): `<YOUR TAKEDOWN EMAIL>`.
2. Promise a reply within a stated time (for example 5 working days).
3. Ask the person for the image file name or a link plus a short description of why they are in it.
   Do **not** ask them for ID documents.
4. If valid: delete the image and its label from your copy, publish a new dataset revision without
   it, and add the file name to `takedown_list.txt` so it is never re-added. Reply to confirm.
5. Tell users old revisions may still exist in their copies and ask them to delete the file.
6. A person who is unhappy can complain to the Information Regulator; say so in the card.
7. If you ever publish something that should not have been public (a breach), POPIA expects you
   to notify the Information Regulator and affected people: look up section 22 right away.

## 6. Before you press publish: checklist

- [ ] Originals and videos are NOT inside the release folder.
- [ ] `verify_release.py` prints OK.
- [ ] I looked at a random sample of at least 50 blurred images.
- [ ] No children as clear subjects, no private property, no readable text like phone numbers.
- [ ] The dataset card names the purpose, the takedown address and the licence.
- [ ] I (not Claude) ran any upload, with my own token.
