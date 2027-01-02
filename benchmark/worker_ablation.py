"""Peak host memory of the Alpamayo SFT data loader across DataLoader and cache settings.

Follows the ablation suggested in NVlabs/alpamayo-recipes issue #35: start from the
settings used before PR #22, add workers, prefetch and persistence with both caches off,
then turn on the ZIP cache. Each configuration runs in a fresh process.

Uses the real PhysicalAIAVDatasetLocalInterface and real DataLoader workers on synthetic
video. CPU only. It does not cover the collate cache, a model, a GPU or the PAI dataset.
Put it next to memory_check.py, which provides the synthetic dataset.

    python worker_ablation.py --upstream alpamayo-recipes --fix recipes-fix
"""
import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from memory_check import CAMERAS, enable_cache, make_dataset

# name: (checkout, zip cache, workers, prefetch factor, persistent workers)
CONFIGS = {
    "before #22: 2 workers": ("upstream", False, 2, 2, False),
    "4 workers": ("upstream", False, 4, 2, False),
    "8 workers": ("upstream", False, 8, 2, False),
    "+ prefetch 4": ("upstream", False, 8, 4, False),
    "+ persistent workers": ("upstream", False, 8, 4, True),
    "+ ZIP cache (current default)": ("upstream", True, 8, 4, True),
    "+ bounded ZIP cache (#67)": ("fix", True, 8, 4, True),
}


def used_mb() -> float:
    """System-wide, so batches waiting in shared memory are counted."""
    memory = psutil.virtual_memory()
    return (memory.total - memory.available) / 1e6


def measure(name: str, recipes: Path, data: Path, epochs: int, step: float) -> None:
    _, cache, workers, prefetch, persistent = CONFIGS[name]
    sys.path.insert(0, str(recipes / "src"))
    from alpamayo.data import pai_utils

    if cache:
        enable_cache(recipes, 16)
    times = np.array([3_000_000, 3_100_000, 3_200_000, 3_300_000])

    class Clips(torch.utils.data.Dataset):
        def __init__(self):
            self.avdi = pai_utils.PhysicalAIAVDatasetLocalInterface(str(data))
            self.ids = self.avdi.get_all_clip_ids()

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            out = [self.avdi.get_clip_feature(self.ids[i], c).decode_images_from_timestamps(times)
                   for c in CAMERAS]
            return torch.from_numpy(np.stack([o[0] if isinstance(o, tuple) else o for o in out]))

    torch.manual_seed(0)
    dataset = Clips()
    time.sleep(1)
    base, peak, epoch, stop = used_mb(), [0.0] * epochs, [0], threading.Event()

    def watch():
        while not stop.wait(0.05):
            peak[epoch[0]] = max(peak[epoch[0]], used_mb() - base)

    threading.Thread(target=watch, daemon=True).start()
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True, num_workers=workers,
                                         prefetch_factor=prefetch, persistent_workers=persistent)
    for epoch[0] in range(epochs):
        for _ in loader:
            time.sleep(step)  # stands in for the training step, so prefetch queues fill up
    stop.set()
    print(json.dumps([round(p) for p in peak]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--fix", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--step", type=float, default=0.15)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--one", help=argparse.SUPPRESS)
    parser.add_argument("--data", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        measure(args.one, getattr(args, CONFIGS[args.one][0]), args.data, args.epochs, args.step)
        return
    with tempfile.TemporaryDirectory() as tmp:
        make_dataset(Path(tmp), args.clips)
        print("| Setting | " + " | ".join(f"Epoch {e + 1}" for e in range(args.epochs)) + " |")
        print("| --- |" + " ---: |" * args.epochs)
        for name in CONFIGS:
            runs = [json.loads(subprocess.run(
                [sys.executable, __file__, *sys.argv[1:], "--one", name, "--data", tmp],
                check=True, capture_output=True, text=True).stdout.splitlines()[-1])
                for _ in range(args.repeats)]
            cells = [f"{np.median(c):,.0f} ({min(c):,}-{max(c):,})" for c in zip(*runs)]
            print(f"| {name} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
