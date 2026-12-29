"""Memory regression check for the Alpamayo SFT ZIP feature cache.

Simulates one data-loader worker reading each clip once, using the real
PhysicalAIAVDatasetLocalInterface from alpamayo-recipes and real PyAV readers on
synthetic video. Exits 1 if steady-state memory growth exceeds the budget.

CPU only. No GPU, model weights or NVIDIA dataset needed.
"""
import argparse
import importlib.util
import inspect
import io
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import av
import numpy as np
import pandas as pd
import psutil

CAMERAS = ["camera_front_wide_120fov", "camera_cross_left_120fov",
           "camera_cross_right_120fov", "camera_front_tele_30fov"]
FRAMES, FPS = 600, 30  # 20 s clips


def make_video() -> bytes:
    """Encode one 640x360 clip of block noise, so it does not compress to nothing."""
    buf = io.BytesIO()
    rng = np.random.default_rng(0)
    with av.open(buf, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        stream.bit_rate, stream.gop_size = 2_000_000, FPS
        for _ in range(FRAMES):
            blocks = rng.integers(0, 255, (45, 80, 3), dtype=np.uint8)
            image = np.kron(blocks, np.ones((8, 8, 1), np.uint8))
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode())
    return buf.getvalue()


def make_dataset(root: Path, clips: int) -> float:
    """Write a minimal dataset in the layout the recipe reads. Returns clip size in MB."""
    video = make_video()
    stamps = io.BytesIO()
    pd.DataFrame({"timestamp": np.arange(FRAMES) * 33_333}).to_parquet(stamps)
    ids = [f"clip{i:04d}" for i in range(clips)]
    for camera in CAMERAS:
        with zipfile.ZipFile(root / f"{camera}.zip", "w") as archive:
            for clip in ids:
                archive.writestr(f"{clip}.mp4", video)
                archive.writestr(f"{clip}.ts.parquet", stamps.getvalue())
    files = json.dumps({"video": "{clip_id}.mp4", "frame_timestamps": "{clip_id}.ts.parquet"})
    pd.DataFrame({"feature": CAMERAS, "directory": "camera",
                  "chunk_path": [f"{c}.zip" for c in CAMERAS],
                  "clip_files_in_zip": files}).to_csv(root / "features.csv", index=False)
    pd.DataFrame({"chunk": 0, "clip_is_valid": True, "split": "train"},
                 index=pd.Index(ids, name="clip_id")).to_parquet(root / "clip_index.parquet")
    return len(video) / 1e6


def enable_cache(recipes: Path, entries: int) -> str:
    """Turn on the recipe's cache. Older versions take no size limit."""
    path = recipes / "recipes/alpamayo1_sft/performance/apply_optimizations.py"
    spec = importlib.util.spec_from_file_location("apply_optimizations", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if inspect.signature(module.enable_zip_cache).parameters:
        module.enable_zip_cache(entries)
        return f"bounded cache ({entries} entries)"
    module.enable_zip_cache()
    return "unbounded cache"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipes", type=Path, required=True, help="alpamayo-recipes checkout")
    parser.add_argument("--no-cache", action="store_true", help="measure with the cache off")
    parser.add_argument("--entries", type=int, default=16)
    parser.add_argument("--clips", type=int, default=80)
    parser.add_argument("--budget", type=float, default=5.0,
                        help="allowed growth over the second half of the run, MB per clip")
    parser.add_argument("--json", type=Path, help="write the measurements here")
    args = parser.parse_args()

    sys.path.insert(0, str(args.recipes / "src"))
    from alpamayo.data import pai_utils

    mode = "cache off" if args.no_cache else enable_cache(args.recipes, args.entries)
    with tempfile.TemporaryDirectory() as tmp:
        clip_mb = make_dataset(Path(tmp), args.clips)
        dataset = pai_utils.PhysicalAIAVDatasetLocalInterface(tmp)
        process = psutil.Process()
        times = np.array([3_000_000, 3_100_000, 3_200_000, 3_300_000])
        base, growth, start = process.memory_info().rss, [], time.perf_counter()
        for clip in dataset.get_all_clip_ids():
            for camera in CAMERAS:
                dataset.get_clip_feature(clip, camera).decode_images_from_timestamps(times)
            growth.append(round((process.memory_info().rss - base) / 1e6, 1))
        seconds = time.perf_counter() - start

    half = len(growth) // 2
    slope = (growth[-1] - growth[half - 1]) / (len(growth) - half)
    passed = slope <= args.budget
    print(f"{mode}: +{growth[-1]:.0f} MB after {args.clips} clips, "
          f"{slope:.1f} MB/clip over the second half (budget {args.budget:g}), {seconds:.1f} s "
          f"-> {'PASS' if passed else 'FAIL'}")
    if args.json:
        args.json.write_text(json.dumps({"mode": mode, "clip_mb": round(clip_mb, 2),
                                         "growth_mb": growth, "slope_mb_per_clip": round(slope, 2),
                                         "seconds": round(seconds, 1), "passed": passed}) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
