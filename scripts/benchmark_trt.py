"""Step 5: how fast does your model run on your GPU? ONNX Runtime vs TensorRT FP16 vs INT8.

First run builds TensorRT engines from the ONNX file (INT8 can take several minutes) and caches
them in models/. Later runs reuse them.

Examples:
    python scripts/benchmark_trt.py --check-env
    python scripts/benchmark_trt.py --onnx models/best.onnx --images data/yolo/images/val
    python scripts/benchmark_trt.py --onnx models/best.onnx --images data/frames --only fp16
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.bench import Timing, load_batch, results_table, time_backend  # noqa: E402

ORT_LABEL = "ONNX Runtime FP32 (CUDA)"


def check_env() -> bool:
    """Print what is installed so problems are obvious. Returns True if the GPU stack looks usable."""
    ok = True
    try:
        import torch
        print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, "
              f"GPU available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {p.major}.{p.minor}")
        else:
            ok = False
            print("  -> torch cannot see your GPU. Install the CUDA build of torch (see README).")
    except ImportError:
        ok = False
        print("torch: NOT installed (README step 5)")
    try:
        import onnxruntime as ort
        print(f"onnxruntime {ort.__version__}, providers: {ort.get_available_providers()}")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            ok = False
            print("  -> need the onnxruntime-gpu package (not plain onnxruntime).")
    except ImportError:
        ok = False
        print("onnxruntime: NOT installed")
    try:
        import tensorrt as trt
        print(f"tensorrt {trt.__version__}")
        if int(trt.__version__.split(".")[0]) >= 11:
            ok = False
            print("  -> this script uses the INT8 calibrator API removed in TensorRT 11.\n"
                  '     Install: pip install "tensorrt-cu12>=10,<11"')
    except ImportError:
        ok = False
        print("tensorrt: NOT installed (README step 5)")
    return ok


def run_ort(onnx: Path, inputs, args) -> tuple[Timing, list[np.ndarray]]:
    import onnxruntime as ort
    import torch  # noqa: F401  (imported first so ORT can find the CUDA DLLs that ship with torch)
    try:
        ort.preload_dlls()
    except Exception as e:  # older ORT or missing DLLs: the session below will say so
        print("preload_dlls skipped:", e)
    sess = ort.InferenceSession(str(onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    label = ORT_LABEL
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        label = "ONNX Runtime FP32 (CPU - CUDA failed to load!)"
        print("WARNING: ONNX Runtime fell back to CPU. Run --check-env and see the README.")
    name = sess.get_inputs()[0].name

    def run(x):
        return sess.run(None, {name: x})[0]

    timing = time_backend(label, run, inputs, args.warmup, args.iters)
    return timing, [run(x) for x in inputs[:args.drift_frames]]


def build_engine(onnx: Path, precision: str, calib_inputs, engine_path: Path, workspace_gb: float):
    """Build and save a TensorRT engine. precision is 'fp16' or 'int8'."""
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # TensorRT 10: batch is always explicit
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse {onnx}:\n{errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * 2**30))
    config.set_flag(trt.BuilderFlag.FP16)  # INT8 builds also allow FP16 for layers that cannot be INT8
    calib = None
    if precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        cache = engine_path.with_suffix(".calib")
        cache.unlink(missing_ok=True)  # a stale cache from another model would silently ruin accuracy

        class Calibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self):
                super().__init__()
                self.batches = iter(calib_inputs)
                self.device_buf = torch.empty(calib_inputs[0].shape, dtype=torch.float32, device="cuda")

            def get_batch_size(self):
                return 1

            def get_batch(self, names):
                x = next(self.batches, None)
                if x is None:
                    return None  # tells TensorRT we are out of calibration images
                self.device_buf.copy_(torch.from_numpy(x))
                return [int(self.device_buf.data_ptr())]

            def read_calibration_cache(self):
                return cache.read_bytes() if cache.exists() else None

            def write_calibration_cache(self, data):
                cache.write_bytes(bytes(data))

        calib = Calibrator()  # keep a reference: TensorRT does not
        config.int8_calibrator = calib
    print(f"Building {precision.upper()} engine (this can take a few minutes)...")
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed (see messages above)")
    engine_path.write_bytes(bytes(blob))
    return engine_path


class TrtRunner:
    """Runs a saved engine. Inputs/outputs live in torch CUDA tensors so we need no extra CUDA package."""

    def __init__(self, engine_path: Path):
        import tensorrt as trt
        import torch
        self.torch = torch
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.ctx.get_tensor_shape(name))
            np_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            tdtype = torch.from_numpy(np.empty(0, np_dtype)).dtype
            buf = torch.empty(shape, dtype=tdtype, device="cuda")
            self.ctx.set_tensor_address(name, int(buf.data_ptr()))
            is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            (self.inputs if is_input else self.outputs).append(buf)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        self.inputs[0].copy_(torch.from_numpy(x))
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.outputs[0].float().cpu().numpy()  # .cpu() waits for the GPU to finish


def drift(reference: list[np.ndarray], other: list[np.ndarray]) -> str:
    if not reference or reference[0].shape != other[0].shape:
        return "n/a"
    d = np.mean([np.abs(a.astype(np.float32) - b).mean() for a, b in zip(reference, other, strict=False)])
    return f"{d:.5f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--check-env", action="store_true", help="print installed versions and exit")
    p.add_argument("--onnx", type=Path, default=Path("models/best.onnx"))
    p.add_argument("--images", type=Path, default=Path("data/yolo/images/val"),
                   help="folder of real road frames (used for timing inputs)")
    p.add_argument("--calib-images", type=Path, default=None,
                   help="frames for INT8 calibration (default: --images). Use frames NOT in val if you can")
    p.add_argument("--n-calib", type=int, default=200, help="how many calibration frames")
    p.add_argument("--imgsz", type=int, default=640, help="must equal the size you exported with")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--drift-frames", type=int, default=20)
    p.add_argument("--workspace-gb", type=float, default=3.0, help="TensorRT scratch memory (card has 6 GB)")
    p.add_argument("--only", nargs="+", choices=["ort", "fp16", "int8"], default=["ort", "fp16", "int8"])
    p.add_argument("--rebuild", action="store_true", help="rebuild engines even if cached")
    p.add_argument("--out", type=Path, default=Path("models/benchmark_results.md"))
    args = p.parse_args()

    if args.check_env:
        sys.exit(0 if check_env() else 1)
    if not check_env():
        sys.exit("\nFix the items above first (see README step 5).")
    import torch
    if not args.onnx.exists():
        sys.exit(f"{args.onnx} not found. Download best.onnx from your Kaggle notebook output.")

    inputs = load_batch(args.images, 64, args.imgsz)
    print(f"\nLoaded {len(inputs)} timing frames from {args.images}")
    rows: list[Timing] = []
    notes: list[str] = []
    reference: list[np.ndarray] = []
    drifts: dict[str, str] = {}

    if "ort" in args.only:
        t, reference = run_ort(args.onnx, inputs, args)
        rows.append(t)
        drifts[t.label] = "0 (reference)"
        print(f"{t.label}: {t.fps:.1f} FPS")

    for prec in ("fp16", "int8"):
        if prec not in args.only:
            continue
        engine_path = args.onnx.with_suffix(f".{prec}.engine")
        if args.rebuild or not engine_path.exists():
            calib = []
            if prec == "int8":
                calib = load_batch(args.calib_images or args.images, args.n_calib, args.imgsz)
                print(f"INT8 calibration with {len(calib)} frames")
            build_engine(args.onnx, prec, calib, engine_path, args.workspace_gb)
        runner = TrtRunner(engine_path)
        t = time_backend(f"TensorRT {prec.upper()}", runner, inputs, args.warmup, args.iters,
                         sync=torch.cuda.synchronize)
        rows.append(t)
        drifts[t.label] = drift(reference, [runner(x) for x in inputs[:args.drift_frames]])
        print(f"{t.label}: {t.fps:.1f} FPS")

    gpu = torch.cuda.get_device_name(0)
    table = results_table(rows, baseline=ORT_LABEL)
    drift_lines = "\n".join(f"- {k}: {v}" for k, v in drifts.items())
    report = (
        f"# Benchmark: {args.onnx.name} on {gpu}\n\n"
        f"{args.imgsz}x{args.imgsz} input, batch 1, {args.iters} timed runs after {args.warmup} warm-up.\n"
        "Latency includes copying the frame to the GPU and the result back, but NOT image decoding "
        "or box post-processing.\n\n"
        f"{table}\n\nOutput drift vs FP32 (mean absolute difference, rough accuracy hint):\n{drift_lines}\n"
    )
    notes.append(
        "The GTX 1660 SUPER has no tensor cores, so FP16 gains are usually modest and INT8 may "
        "even be slower than FP16. Check accuracy with `yolo val` before trusting an INT8 engine."
    )
    print("\n" + report + "\nNote: " + notes[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report + "\nNote: " + notes[0] + "\n")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
