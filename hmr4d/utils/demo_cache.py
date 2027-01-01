import hashlib
import json
from pathlib import Path


def demo_output_dir(output_dir, video_path, static_cam, use_dpvo, f_mm):
    """Keep a demo run's video, preprocessing, predictions and renders together."""
    mode = "static" if static_cam else "dpvo" if use_dpvo else "simple_vo"
    focal = float(f_mm) if f_mm is not None else None
    digest = hashlib.sha256(json.dumps([mode, focal]).encode())
    with Path(video_path).open("rb") as video:
        for chunk in iter(lambda: video.read(1024 * 1024), b""):
            digest.update(chunk)
    key = digest.hexdigest()

    # Keep the original layout for the first run. Never adopt unmarked results
    # from an older demo, even if the frame count and resolution happen to match.
    root = Path(output_dir)
    for folder in (root, root / "runs" / key[:16]):
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / ".gvhmr-input"
        if not any(folder.iterdir()):
            with marker.open("x", encoding="ascii") as stream:
                stream.write(key)
            return folder
        if marker.is_file() and marker.read_bytes() == key.encode("ascii"):
            return folder
    raise FileExistsError(f"Cannot verify cached results at {folder}. Choose a fresh --output_root.")
