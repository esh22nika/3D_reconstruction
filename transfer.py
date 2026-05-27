"""
TRANSFER HELPER
Compresses session data and prints upload instructions.
Run after capture.py finishes.

Usage:
    python transfer.py --session_dir ./session_20260527_133000
"""

import argparse
import os
import subprocess
import json
from pathlib import Path


def estimate_size(session_dir: Path) -> float:
    total = sum(f.stat().st_size for f in session_dir.rglob("*") if f.is_file())
    return total / (1024 ** 2)  # MB


def compress_depth(session_dir: Path):
    """
    Recompress depth .npy files to .npz (lossless, ~3x smaller).
    Saves significant upload bandwidth.
    """
    import numpy as np
    depth_dir = session_dir / "depth"
    files = sorted(depth_dir.glob("*.npy"))
    print(f"[COMPRESS] Recompressing {len(files)} depth frames...")
    for f in files:
        arr = np.load(f)
        np.savez_compressed(f.with_suffix(".npz"), depth=arr)
        f.unlink()
    print(f"[COMPRESS] Done. Depth dir size: {estimate_size(depth_dir):.1f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_dir", required=True)
    parser.add_argument("--compress_depth", action="store_true",
                        help="Recompress depth npy→npz (3x smaller, recommended)")
    parser.add_argument("--jupyterhub_url", default="",
                        help="Optional: JupyterHub SSH address for rsync")
    args = parser.parse_args()

    session_dir = Path(args.session_dir)
    assert session_dir.exists(), f"Session dir not found: {session_dir}"

    with open(session_dir / "metadata.json") as f:
        meta = json.load(f)

    print(f"\n[SESSION] {session_dir.name}")
    print(f"  Frames:   {meta['total_frames']}")
    print(f"  Duration: {meta['duration_s']:.1f}s")

    if args.compress_depth:
        compress_depth(session_dir)

    size_mb = estimate_size(session_dir)
    print(f"\n[SIZE] Total session: {size_mb:.1f} MB")

    # Zip
    zip_name = f"{session_dir.name}.zip"
    print(f"\n[ZIP] Creating {zip_name}...")
    subprocess.run(["zip", "-r", "-q", zip_name, str(session_dir)], check=True)
    zip_size = os.path.getsize(zip_name) / (1024 ** 2)
    print(f"[ZIP] Done: {zip_name} ({zip_size:.1f} MB)")

    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║  TRANSFER TO JUPYTERHUB                                          ║
╠══════════════════════════════════════════════════════════════════╣
║  Option 1 — JupyterHub file browser:                             ║
║    Upload {zip_name} via the browser upload button               ║
║    Then in a cell: !unzip {zip_name} -d /data/sessions/          ║
║                                                                  ║
║  Option 2 — rsync (if SSH access available):                     ║
║    rsync -avz --progress {zip_name} \\                            ║
║      user@jupyterhub.server.com:/data/sessions/                  ║
║                                                                  ║
║  Option 3 — scp:                                                 ║
║    scp {zip_name} user@jupyterhub.server.com:/data/sessions/     ║
╚══════════════════════════════════════════════════════════════════╝
""")

    print("[NEXT] On JupyterHub, open: offline_reconstruction.ipynb")


if __name__ == "__main__":
    main()