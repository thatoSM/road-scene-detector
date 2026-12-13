# What is NOT tested yet

This project was written in a cloud sandbox with no GPU and no real road footage.
Automatic tests cover the pure-Python parts. Everything below must be run by you on your PC.
Tick the box and note any problem when you have tried it.

(Each pull request adds its own items here.)

## Frame extraction
- [ ] `extract_frames.py` on a real phone video (.mp4/.mov, H.264/HEVC). Tests only used a synthetic MJPG clip. Check phone videos shot in portrait come out the right way up.
- [ ] Default thresholds (`--blur-threshold 60`, `--dup-threshold 4`) keep sensible frames on your footage. Tune them if not.

- [ ] Step 0 setup commands in the README work on your Windows PC.
