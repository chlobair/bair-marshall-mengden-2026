#!/usr/bin/env python3
"""
Keyboard-driven manual video annotator.

Press a behavior key to start a bout and press it again to end it. Bouts of
different behaviors may overlap. Bout boundaries are snapped to the displayed
frame, and every bout is written as one row of a CSV file.

Keys
  behavior keys   start / stop a bout (defined in the ethogram JSON)
  space           play / pause
  , .             one frame back / forward
  [ ]             one second back / forward
  - =             previous / next logged bout
  ; '             slower / faster playback
  u               undo the last bout (or cancel an open one)
  s               save
  q, esc          save and quit
  ?               print the key list

Ethogram JSON
  {"name": "maternal_behavior",
   "behaviors": [{"key": "p", "name": "pup_sniff"},
                 {"key": "r", "name": "retrieval"}]}

Usage
  python manual_vid_annotator.py SESSION_FOLDER ETHOGRAM.json --subject M01
  python manual_vid_annotator.py VIDEO.mp4 ETHOGRAM.json --out ./annotations
  python manual_vid_annotator.py --make-ethogram my_behaviors.json sniff groom rear
"""

import argparse
import json
import os
import sys

RESERVED_KEYS = {" ", ",", ".", "[", "]", "-", "=", ";", "'", "u", "s", "q", "?"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv"}
CSV_COLUMNS = ["session_id", "subject", "ethogram", "behavior", "key",
               "start_time_s", "stop_time_s", "duration_s",
               "start_frame", "stop_frame"]


def load_ethogram(path):
    """Read and check an ethogram JSON file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Ethogram file not found: {path}")
    with open(path, "r") as f:
        data = json.load(f)

    if "name" not in data or "behaviors" not in data:
        raise ValueError('Ethogram must have "name" and "behaviors" fields.')
    if not data["behaviors"]:
        raise ValueError("Ethogram has no behaviors defined.")

    seen = set()
    for i, b in enumerate(data["behaviors"]):
        if "key" not in b or "name" not in b:
            raise ValueError(f"Behavior {i} is missing 'key' or 'name'.")
        k = str(b["key"]).lower()
        b["key"] = k
        if len(k) != 1:
            raise ValueError(f"Behavior '{b['name']}': key must be one character, got '{k}'.")
        if k in RESERVED_KEYS:
            raise ValueError(f"Behavior '{b['name']}' uses reserved key '{k}'. "
                             f"Reserved: {' '.join(sorted(RESERVED_KEYS))}")
        if k in seen:
            raise ValueError(f"Duplicate key '{k}' in ethogram.")
        seen.add(k)
    return data


def make_ethogram(path, name, behavior_names):
    """Write a starter ethogram with keys 1-9 assigned in order."""
    if len(behavior_names) > 9:
        raise ValueError("--make-ethogram assigns keys 1-9; edit the JSON by hand for more behaviors.")
    eth = {"name": name,
           "behaviors": [{"key": str(i + 1), "name": nm} for i, nm in enumerate(behavior_names)]}
    with open(path, "w") as f:
        json.dump(eth, f, indent=2)
        f.write("\n")
    print(f"Ethogram saved: {path}")
    print(json.dumps(eth, indent=2))


class AnnotatorState:
    """Open bouts and the log of completed bouts. Times are frame / fps."""

    def __init__(self, ethogram, fps, session_id, subject_id):
        self.eth = ethogram
        self.fps = float(fps)
        self.session_id = session_id
        self.subject_id = subject_id
        self.behaviors = ethogram["behaviors"]
        self.n = len(self.behaviors)
        self.key_to_idx = {b["key"]: i for i, b in enumerate(self.behaviors)}
        self.on = [False] * self.n
        self.start_frame = [None] * self.n
        self.events = []

    def toggle(self, idx, frame):
        b = self.behaviors[idx]
        if not self.on[idx]:
            self.on[idx] = True
            self.start_frame[idx] = frame
            return f"START {b['name']} @ f{frame}"
        sf = self.start_frame[idx]
        ev = {
            "session_id": self.session_id,
            "subject": self.subject_id,
            "ethogram": self.eth["name"],
            "behavior": b["name"],
            "key": b["key"],
            "start_frame": int(sf),
            "stop_frame": int(frame),
            "start_time_s": sf / self.fps,
            "stop_time_s": frame / self.fps,
            "duration_s": (frame - sf) / self.fps,
        }
        self.events.append(ev)
        self.on[idx] = False
        self.start_frame[idx] = None
        return f"STOP  {b['name']} @ f{frame} ({ev['duration_s']:.3f} s)"

    def toggle_by_key(self, key, frame):
        if key in self.key_to_idx:
            return self.toggle(self.key_to_idx[key], frame)
        return None

    def undo(self):
        """Cancel an open bout if there is one, otherwise drop the last logged bout."""
        active = [i for i, v in enumerate(self.on) if v]
        if active:
            i = active[-1]
            self.on[i] = False
            self.start_frame[i] = None
            return f"UNDO: cancelled open {self.behaviors[i]['name']}"
        if self.events:
            ev = self.events.pop()
            return f"UNDO: removed {ev['behavior']} [{ev['start_time_s']:.3f}-{ev['stop_time_s']:.3f}]"
        return "UNDO: nothing to undo"

    def event_frames_sorted(self):
        return sorted({e["start_frame"] for e in self.events})

    def prev_event_frame(self, frame):
        fs = [f for f in self.event_frames_sorted() if f < frame]
        return fs[-1] if fs else None

    def next_event_frame(self, frame):
        fs = [f for f in self.event_frames_sorted() if f > frame]
        return fs[0] if fs else None

    def close_active(self, frame):
        """End any open bouts at `frame` (used on quit)."""
        return [self.toggle(i, frame) for i in range(self.n) if self.on[i]]

    def save_csv(self, out_path):
        rows = sorted(self.events, key=lambda e: e["start_time_s"])
        if not rows:
            return False
        import csv
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in CSV_COLUMNS})
        return True


def resolve_video(path):
    """Accept a video file or a folder holding exactly one video.

    Returns (video_path, session_id). The session id is the folder name in
    folder mode and the file stem otherwise."""
    path = os.path.abspath(path)

    if os.path.isdir(path):
        vids = sorted(f for f in os.listdir(path)
                      if os.path.splitext(f)[1].lower() in VIDEO_EXTS
                      and os.path.isfile(os.path.join(path, f)))
        if not vids:
            raise FileNotFoundError(f"No video file found in {path}\n"
                                    f"Looked for: {', '.join(sorted(VIDEO_EXTS))}")
        if len(vids) > 1:
            raise ValueError(f"{path} contains {len(vids)} videos; expected one:\n  "
                             + "\n  ".join(vids) + "\nPass the video file instead.")
        return os.path.join(path, vids[0]), os.path.basename(path)

    if os.path.isfile(path):
        return path, os.path.splitext(os.path.basename(path))[0]

    raise FileNotFoundError(f"Not a file or folder: {path}")


def open_video(video_path):
    """Open with decord. On Windows, decord can fail on paths with spaces or
    non-ASCII characters; in that case the file is passed as a handle, which
    loads it into memory."""
    import decord
    try:
        return decord.VideoReader(video_path)
    except (RuntimeError, OSError):
        print("  (opening by path failed; retrying through a file handle)")
        return decord.VideoReader(open(video_path, "rb"))


def print_help(eth):
    print(f"\nEthogram: {eth['name']}")
    for b in eth["behaviors"]:
        print(f"  {b['key']}       {b['name']}")
    print("  space   play / pause")
    print("  , .     one frame back / forward")
    print("  [ ]     one second back / forward")
    print("  - =     previous / next logged bout")
    print("  ; '     slower / faster playback")
    print("  u       undo")
    print("  s       save")
    print("  q, esc  save and quit")
    print("  ?       this list\n")


def run_annotator(video_path, ethogram_path, out_dir=None, subject_id=None, session_id=None):
    import cv2
    import numpy as np

    eth = load_ethogram(ethogram_path)
    resolved_path, default_session = resolve_video(video_path)

    vr = open_video(resolved_path)
    n_frames = len(vr)
    fps = float(vr.get_avg_fps())

    # Some AVI files open but cannot be seeked; catch that before scoring starts.
    try:
        _ = vr[0]
    except Exception:
        raise SystemExit("\nThe video opened but frames cannot be seeked.\n"
                         "Re-encode it once and annotate the copy:\n"
                         f'    python repair_video.py "{resolved_path}"\n')

    print(f"Loaded {resolved_path}")
    print(f"  {fps:.3f} fps, {n_frames} frames, {n_frames / fps:.1f} s")

    if session_id is None:
        session_id = default_session
    if subject_id is None:
        try:
            subject_id = input("Subject ID (enter to leave blank): ").strip()
        except EOFError:
            subject_id = ""
    if out_dir is None:
        out_dir = os.path.dirname(resolved_path)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{session_id}_annotations.csv")

    st = AnnotatorState(eth, fps, session_id, subject_id)

    win = f"Annotator: {session_id} [{eth['name']}]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    cur = 0
    playing = False
    rate = 1.0
    rate_min, rate_max = 0.125, 8.0

    def get_frame_bgr(idx):
        idx = max(0, min(idx, n_frames - 1))
        return cv2.cvtColor(vr[idx].asnumpy(), cv2.COLOR_RGB2BGR)

    def draw_overlay(img, idx):
        h, w = img.shape[:2]
        bar_h = 26 + 20 * ((st.n + 1) // 2)
        canvas = np.zeros((h + bar_h, w, 3), np.uint8)
        canvas[:h] = img
        status = (f"t={idx / fps:7.3f}s  f={idx}/{n_frames - 1}  "
                  f"{'PLAY' if playing else 'PAUSE'} {rate:.2f}x  bouts={len(st.events)}")
        cv2.putText(canvas, status, (8, h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        for i, b in enumerate(st.behaviors):
            col = 0 if i % 2 == 0 else w // 2
            row = h + 40 + 20 * (i // 2)
            txt = f"[{b['key']}] {b['name']}: {'ON' if st.on[i] else 'off'}"
            color = (80, 230, 80) if st.on[i] else (140, 140, 140)
            cv2.putText(canvas, txt, (col + 8, row),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return canvas

    def show(idx):
        cv2.imshow(win, draw_overlay(get_frame_bgr(idx), idx))

    print_help(eth)
    show(cur)

    while True:
        # While playing, the wait doubles as the frame interval; while paused, wait for a key.
        delay = max(1, int(1000.0 / (fps * rate))) if playing else 0
        key = cv2.waitKey(delay) & 0xFF

        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

        if key == 0xFF:
            if playing:
                cur += 1
                if cur >= n_frames - 1:
                    cur = n_frames - 1
                    playing = False
                show(cur)
            continue

        ch = chr(key) if 32 <= key < 127 else None

        if key in (ord('q'), 27):
            break
        elif key == 32:
            playing = not playing
            show(cur)
        elif ch == ',':
            playing = False; cur = max(0, cur - 1); show(cur)
        elif ch == '.':
            playing = False; cur = min(n_frames - 1, cur + 1); show(cur)
        elif ch == '[':
            playing = False; cur = max(0, cur - int(round(fps))); show(cur)
        elif ch == ']':
            playing = False; cur = min(n_frames - 1, cur + int(round(fps))); show(cur)
        elif ch == '-':
            pf = st.prev_event_frame(cur)
            if pf is None:
                print("No earlier bout.")
            else:
                playing = False; cur = pf; show(cur)
        elif ch == '=':
            nf = st.next_event_frame(cur)
            if nf is None:
                print("No later bout.")
            else:
                playing = False; cur = nf; show(cur)
        elif ch == ';':
            rate = max(rate_min, rate / 2.0); show(cur)
        elif ch == "'":
            rate = min(rate_max, rate * 2.0); show(cur)
        elif ch == 'u':
            print(st.undo()); show(cur)
        elif ch == 's':
            if st.save_csv(out_path):
                print(f"Saved: {out_path}")
            else:
                print("No bouts to save yet.")
        elif ch == '?':
            print_help(eth)
        elif ch is not None and ch in st.key_to_idx:
            print(f"[f{cur} / {cur / fps:.3f}s] {st.toggle_by_key(ch, cur)}")
            show(cur)

    for m in st.close_active(cur):
        print("(closed on quit)", m)
    if st.save_csv(out_path):
        print(f"Saved: {out_path}")
    else:
        print("No bouts logged; nothing saved.")
    cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(description="Keyboard-driven manual video annotator.")
    p.add_argument("video", nargs="?",
                   help="video file, or a folder holding one video (the CSV is then named after the folder)")
    p.add_argument("ethogram", nargs="?", help="ethogram JSON")
    p.add_argument("--subject", default=None, help="subject ID written to every row")
    p.add_argument("--session", default=None, help="session ID (default: folder or file name)")
    p.add_argument("--out", default=None, help="output folder for the CSV (default: next to the video)")
    p.add_argument("--make-ethogram", nargs="+", metavar="ARG",
                   help="write a starter ethogram: output path, then behavior names")
    args = p.parse_args(argv)

    if args.make_ethogram:
        path, names = args.make_ethogram[0], args.make_ethogram[1:]
        if not names:
            p.error("--make-ethogram needs an output path followed by at least one behavior name")
        make_ethogram(path, os.path.splitext(os.path.basename(path))[0], names)
        return

    if not args.video or not args.ethogram:
        p.error("a video (or folder) and an ethogram are required")

    run_annotator(args.video, args.ethogram, out_dir=args.out,
                  subject_id=args.subject, session_id=args.session)


if __name__ == "__main__":
    main()
