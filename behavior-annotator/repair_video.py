#!/usr/bin/env python3
"""
Re-encode a video that opens but cannot be seeked by the annotator.

Some AVI files have no usable frame index, so random access fails even though
they play normally. This reads the file frame by frame with OpenCV and writes
an indexed copy. Frame count and frame rate are kept, so annotation times on
the copy match the original.

Usage
  python repair_video.py INPUT.avi [OUTPUT.mp4]
  python repair_video.py SESSION_FOLDER

The default output is <input>_repaired.mp4 next to the source. The re-encode is
lossy (mp4v); keep the original. For a larger, near-lossless copy set
CODEC = "MJPG" and EXT = ".avi".
"""

import os
import sys

CODEC = "mp4v"
EXT = ".mp4"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv"}


def find_video(path):
    """Return a video file path from either a file or a one-video folder."""
    path = os.path.abspath(path)
    if os.path.isdir(path):
        vids = sorted(
            f for f in os.listdir(path)
            if os.path.splitext(f)[1].lower() in VIDEO_EXTS
            and os.path.isfile(os.path.join(path, f))
        )
        if not vids:
            sys.exit(f"No video found in folder: {path}")
        if len(vids) > 1:
            sys.exit(f"Folder has {len(vids)} videos; pass a specific file.\n  "
                     + "\n  ".join(vids))
        return os.path.join(path, vids[0])
    if os.path.isfile(path):
        return path
    sys.exit(f"Not a file or folder: {path}")


def repair(in_path, out_path=None):
    import cv2

    in_path = find_video(in_path)
    if out_path is None:
        root, _ = os.path.splitext(in_path)
        out_path = root + "_repaired" + EXT

    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        sys.exit(f"OpenCV could not open the source either: {in_path}\n"
                 "The codec may be unsupported; try transcoding with ffmpeg.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        cap.release()
        sys.exit("Source reports no frame rate; cannot preserve timing safely.")

    print(f"Source : {in_path}")
    print(f"  {fps:.3f} fps, {w}x{h}, ~{reported} frames (reported)")
    print(f"Output : {out_path}  [{CODEC}]")

    fourcc = cv2.VideoWriter_fourcc(*CODEC)
    vw = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not vw.isOpened():
        cap.release()
        sys.exit(f"Could not open VideoWriter with codec '{CODEC}'.")

    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vw.write(frame)
        n += 1
        if n % 500 == 0:
            print(f"  {n} frames", flush=True)

    cap.release()
    vw.release()

    if n == 0:
        sys.exit("Read 0 frames from source; nothing written.")
    print(f"Done: wrote {n} frames to {out_path}")

    # check that decord can seek the copy
    try:
        import decord
        vr = decord.VideoReader(out_path)
        _ = vr[0]
        _ = vr[len(vr) // 2]
        _ = vr[len(vr) - 1]
        print(f"Verified: decord seeks the repaired file OK "
              f"({len(vr)} frames @ {vr.get_avg_fps():.3f} fps).")
    except Exception as e:
        print(f"WARNING: repaired file still failed a decord seek test: {e}")
        print("Try CODEC='MJPG' / EXT='.avi' at the top of this script.")

    return out_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python repair_video.py INPUT [OUTPUT]")
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else None
    repair(src, dst)
