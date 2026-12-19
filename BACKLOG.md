# Backlog (things that are not free, or need hardware)

Nothing here is built. Each item says what it would cost and what it would change.

| Item | Cost | What it would add |
|---|---|---|
| Run openpilot on a real car with a comma device | A comma four device + car harness (priced on comma.ai/shop; check current price) and a supported car | Real closed-loop driving data; not needed for any lesson here. Also a safety and legal matter: do not do it on public roads without understanding both. |
| Full-resolution openpilot cameras (`fcamera`, `ecamera`) | Free to get, but ~76 MB per camera per minute by an old estimate: a few minutes pass the 500 MB cap and eat your ~13 GB disk | Better test of small objects (traffic lights) than the low-res `qcamera` |
| Large public driving datasets (e.g. comma2k19, comma5k) | Free, but tens of GB, far over the disk and the 500 MB rule | More varied footage for a benchmark. Only worth it with an external drive. |
| Wi-Fi sensing with an ESP32 CSI board | Hardware: an ESP32 board with CSI support (price not checked, look it up before buying) | Detect presence/motion through walls without a camera. Needs hardware; nothing built here |
