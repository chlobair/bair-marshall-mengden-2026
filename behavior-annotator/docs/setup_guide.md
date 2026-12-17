# Video Annotator — Setup Guide

A keyboard-driven tool for manually scoring behaviors in videos. You watch a
video, press a key to mark when each behavior starts and stops, and it saves a
spreadsheet (CSV) of every bout.

This guide walks you through setup from scratch. It assumes **no prior
experience** with Python or the command line. Follow the steps in order. Where
you see a grey box, type that line exactly and press **Enter**.

---

## 1. Get the files

On the repository page, click **Code → Download ZIP** and unzip it. The folder
contains:

| File | What it is |
|------|------------|
| `manual_vid_annotator.py` | the annotation tool |
| `repair_video.py` | a fix for videos that open but cannot be scrolled through (see Troubleshooting) |
| `ethograms/maternal_behavior.json` | an example list of behaviors and their keys |
| `matlab/plotEthogram.m` | *(optional, MATLAB)* plots your results |

Keep these together and do not rename `manual_vid_annotator.py`.

---

## 2. Install Anaconda (one time, skip if you already have it)

Anaconda is a free program that installs Python.

1. Go to **https://www.anaconda.com/download**
2. Download the installer for your computer (Windows).
3. Run it and click through with the **default options**. (You don't need to
   change anything.)

You'll know it worked if you can find **"Anaconda Prompt"** in your Windows
Start menu (search for it).

---

## 3. Put the folder somewhere simple

Move the unzipped folder to a short path, for example:

```
C:\Users\<your-username>\Documents\video_annotator
```

Note this location; you will use it in Step 6.

> **Tip:** avoid spaces and accented characters in the path if you can.

---

## 4. Open the Anaconda Prompt

This is the window where you'll type commands.

- Click the Windows **Start** button, type **`Anaconda Prompt`**, and open it.
- A black (or dark) window appears with a blinking cursor. This is normal —
  you type a line, press Enter, and wait for it to finish before the next line.

> Use **Anaconda Prompt** specifically — not "Command Prompt" or "PowerShell".
> The others won't have the tools set up.

---

## 5. Create the environment and install the tools (one time)

An "environment" is a private sandbox for this tool's software, so it can't
interfere with anything else on your computer.

**5a. Create the environment.** Type this and press Enter:

```
conda create -n annotator python=3.11
```

When it asks `Proceed ([y]/n)?`, type **`y`** and press Enter. Wait for it to
finish (a minute or two).

**5b. Turn the environment on.** Type:

```
conda activate annotator
```

You'll see the start of your prompt line change from `(base)` to
`(annotator)`. That tells you the sandbox is active.

**5c. Install the required packages.** First go to the tool folder (Step 6b shows how), then type:

```
pip install -r requirements.txt
```

Wait for it to finish (it prints a lot of text — that's fine). When the normal
prompt returns with no red error, you're done.

> **Important:** install `opencv-python`, **not** `opencv-python-headless`.
> The headless version has no video window and the tool won't show anything.

**Steps 2–5 are one-time setup.**

---

## 6. Run the annotator

Every time you want to annotate, you'll do three short things in the Anaconda
Prompt: **activate → go to the folder → run**.

**6a. Activate the environment** (if you just opened a fresh Anaconda Prompt):

```
conda activate annotator
```

**6b. Go to your tool folder.** Use the path from Step 3. The `/d` lets it
switch drives if needed. Put the path in **double quotes**:

```
cd /d "C:\Users\<your-username>\Documents\video_annotator"
```

**6c. Run it on a video.** The easiest way: put **one video in its own
folder**, named however you want the results named (e.g. a session ID). Then
point the tool at that folder:

```
python manual_vid_annotator.py "C:\path\to\SessionFolder" ethograms\maternal_behavior.json --subject MOUSE01
```

- The first path is the **folder containing your one video** (in quotes).
- `ethograms\maternal_behavior.json` is the behavior list.
- `--subject MOUSE01` is your animal/subject ID — change it for each session.

A video window opens. It will ask for a Subject ID in the prompt if you didn't
pass one — type it and press Enter, or just press Enter to leave it blank.

> You can also point directly at a video file instead of a folder:
> `python manual_vid_annotator.py "C:\path\to\video.mp4" ethograms\maternal_behavior.json --subject MOUSE01`

---

## 7. How to annotate (the keys)

Click the video window once so it's in focus, then use the keyboard:

| Key | Action |
|-----|--------|
| **(behavior keys)** | press once to **start** a behavior, press again to **stop** it |
| `space` | play / pause |
| `,` and `.` | step back / forward **one frame** (when paused) |
| `[` and `]` | jump back / forward **one second** |
| `-` and `=` | jump to the previous / next thing you already marked |
| `;` and `'` | slow down / speed up playback |
| `u` | **undo** the last thing you marked |
| `s` | save now |
| `q` or `Esc` | quit (it saves automatically) |
| `?` | print the key list to the prompt window |

The behavior keys are printed in the Anaconda
Prompt window when the tool starts, and shown live at the bottom of the video.

**About `undo`:** `u` removes the **most recent** mark only (or cancels a
behavior you've started but not stopped). It can't reach back to fix an older
mistake — for that, edit the saved CSV afterward (delete the wrong row).

When you quit, a file called `<FolderName>_annotations.csv` is saved next to
your video. That's your data — one row per behavior bout.

---

## 8. Setting up your own behaviors (optional)

`ethograms\maternal_behavior.json` defines which behaviors exist and which key triggers
each one. To use different behaviors, open it in a text editor (Notepad is
fine) — it looks like this:

```json
{
  "name": "maternal_behavior",
  "behaviors": [
    {"key": "p", "name": "pup_sniff"},
    {"key": "d", "name": "dig"},
    {"key": "g", "name": "groom_self"},
    {"key": "o", "name": "object_interaction"}
  ]
}
```

- `key` is the keyboard shortcut (one letter or number).
- `name` is the behavior label that appears in your results.

Change the names/keys, or add lines, then save. A few rules:

- Each key must be unique.
- These keys are **reserved** by the tool and can't be used for behaviors:
  `space  ,  .  [  ]  -  =  ;  '  u  s  q  ?`

Save it as a new name (e.g. `my_behaviors.json`) and use that filename in the
run command.

---

## 9. Troubleshooting

| What you see | What it means / what to do |
|--------------|----------------------------|
| `imshow ... is not implemented` or no window appears | You have the wrong OpenCV. Fix it: with the `annotator` environment active, run `pip uninstall opencv-python-headless` then `pip install opencv-python`. |
| `No such file or directory` when opening a video | The path or filename is off. Use **folder mode** (point at the folder, Step 6c) so the tool finds the file for you. Make sure paths with spaces are in double quotes. |
| `Failed to seek_accurate to frame 0` | The video opened but can't be searched through (some AVIs are like this). Fix it once: `python repair_video.py "C:\path\to\that_video.avi"` — this makes a clean `..._repaired.mp4` next to it. Then annotate the repaired file. |
| `conda is not recognized` | You opened the wrong window. Use **Anaconda Prompt**, not Command Prompt. |
| `pip install decord` fails | Try the drop-in alternative: `pip install eva-decord` (nothing else changes). |
| Prompt shows `(base)` not `(annotator)` | Run `conda activate annotator` first. |

---

## 10. Quick reference (after setup is done)

Each session, just three lines in the Anaconda Prompt:

```
conda activate annotator
cd /d "C:\Users\<your-username>\Documents\video_annotator"
python manual_vid_annotator.py "C:\path\to\SessionFolder" ethograms\maternal_behavior.json --subject MOUSE01
```

That's the whole workflow. Press `?` in the video window any time you forget a key.

---

## (Optional) Plotting results in MATLAB

If you have MATLAB and want a quick visual of a session, `plotEthogram.m` reads
the CSV and draws a timeline of every behavior:

```matlab
plotEthogram                                 % opens a file picker
plotEthogram('SessionFolder_annotations.csv')
```

It reads whichever behaviors are in the CSV, so it works with any behavior list.
