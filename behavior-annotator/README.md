# Video behavior annotator

A keyboard-driven tool for scoring behavior bouts in video. Press a key when a
behavior starts and again when it ends; each bout is saved as a row in a CSV
file with frame-exact start and stop times. Bouts of different behaviors can
overlap.

Used for the manual behavior scoring in Bair-Marshall, Mengden et al. (2026).

## Install

```
conda create -n annotator python=3.11
conda activate annotator
pip install -r requirements.txt
```

Install `opencv-python`, not `opencv-python-headless`; the headless build has
no video window. If `decord` does not install, `pip install eva-decord` is a
drop-in replacement.

A step-by-step guide for people new to Python is in
[docs/setup_guide.md](docs/setup_guide.md).

## Use

```
python manual_vid_annotator.py SESSION_FOLDER ethograms/maternal_behavior.json --subject M01
```

`SESSION_FOLDER` holds one video and names the output,
`SESSION_FOLDER_annotations.csv`, which is written next to the video (or to
`--out`). A video file can be given instead of a folder.

| Key | Action |
|---|---|
| behavior keys | start / stop a bout |
| `space` | play / pause |
| `,` `.` | one frame back / forward |
| `[` `]` | one second back / forward |
| `-` `=` | previous / next logged bout |
| `;` `'` | slower / faster playback |
| `u` | undo the last bout, or cancel an open one |
| `s` | save |
| `q` or `Esc` | save and quit |
| `?` | print the key list |

Open bouts are closed at the current frame on quit.

## Ethograms

An ethogram is a JSON file mapping single keys to behavior names:

```json
{
  "name": "maternal_behavior",
  "behaviors": [
    {"key": "p", "name": "pup_sniff"},
    {"key": "r", "name": "retrieval"}
  ]
}
```

Keys must be unique and cannot be one of the control keys above. Two examples
are in `ethograms/`. To start a new one:

```
python manual_vid_annotator.py --make-ethogram my_behaviors.json sniff groom rear
```

## Output

One row per bout, sorted by start time:

| Column | |
|---|---|
| `session_id`, `subject`, `ethogram` | identifiers |
| `behavior`, `key` | what was scored |
| `start_time_s`, `stop_time_s`, `duration_s` | seconds from the first frame (frame / fps) |
| `start_frame`, `stop_frame` | zero-based frame indices |

## Other tools

- `repair_video.py` re-encodes a video that opens but cannot be seeked (some
  AVI files). Frame count and rate are kept, so times match the original.
- `merge_behaviors.py` adds or replaces selected behaviors in finished CSVs
  from a second scoring pass, without touching the originals.
- `matlab/plotEthogram.m` plots one session's bouts and prints per-behavior
  totals.

## License

MIT
