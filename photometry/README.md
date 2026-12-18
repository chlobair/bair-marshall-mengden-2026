# Fiber photometry with video-scored behavior

MATLAB code for the fiber photometry analysis of Fig. 3: from TDT recordings and behavior scored in video to
event-aligned responses compared between conditions, and the relationship between the response on one
presentation and the approach latency on the next.

Behavior is scored with the annotator in [`../behavior-annotator`](../behavior-annotator); its CSV output is read
directly.

## Requirements

- MATLAB (tested with R2025b). No toolboxes are needed.
- The TDT MATLAB SDK (`TDTbin2mat`, tdt.com/support/matlab-sdk) to read TDT blocks. Recordings from other
  systems can be given as `.mat` files instead (see below).

## Run

1. List the recordings in a sessions CSV, one row per recording (see `sessions_example.csv`):

   | Column | |
   |---|---|
   | `session` | a unique name; output is `<session>_processed.mat` |
   | `mouse` | animal ID; responses are averaged per mouse, so n is mice |
   | `condition` | any labels, e.g. `pre` / `post`; compared in the order given in the settings |
   | `included` | `true` / `false` |
   | `raw` | TDT block folder, or a `.mat` file with vectors `sig`, `iso`, `trig` and the rate `sr` |
   | `annotations` | behavior annotator CSV for the session video |

2. Set `sessionsFile`, the TDT store names and the analysis settings at the top of `run_photometry.m`, then run it.

| Step | Function | Output (in `output/`) |
|---|---|---|
| 1 process each recording | `fpProcessSession.m` | `sessions/<session>_processed.mat` |
| 2 compare conditions | `fpGroupCompare.m` | `compare/`: per-mouse values, mean traces, heat map rows and `stats.csv` for each behavior |
| 3 presentation to presentation | `fpBlockDynamics.m` | `blocks/`: blocks, response(k) / latency(k+1) pairs, per-mouse averages, `correlations.csv` |

## Processing a recording

- **Sync to video.** The video frame where the excitation LED comes on is scored as a behavior
  (`blue_light_on`). The sample where the LED switches on is found in the signal channel (where it first crosses
  half of the step out of the dark floor) and set equal to that video time, so every behavior time can be read
  against the photometry. Data before the LED onset and the first 60 s after it are discarded.
- **TTL pulses.** Pulses on the trigger input (e.g. a sound played by the rig) are converted to video time and
  added to the behaviors as `TTL`. They are aligned like any scored behavior; with `G.instanceMode = 'first'`
  and `G.boutGap`, each pulse train counts once, at its first pulse.
- **dF/F.** Both channels are smoothed with a 0.49 s moving average, the isosbestic channel is fit to the signal
  by least squares, and dF/F = (signal − fit) / fit. Stretches where either LED dropped out are left out of the
  fit and set to NaN. The fit quality is checked; if the isosbestic channel does not track the signal,
  `dffMethod = 'baselineFit'` (or `'auto'`) uses a polynomial fit to the signal over time instead.
- **z-score.** dF/F is z-scored to a baseline period: by default the 120 s before the first `subject_in`, or the
  whole trace, or a fixed stretch of video time.

## Comparing conditions

Each event is cut from −5 to 15 s around onset and has its own −5 to 0 s mean subtracted. Bouts shorter than
0.5 s are not used as events. The response is the mean over 0–5 s (peak, area and peak latency are also
written). Events are averaged within a recording, recordings within a mouse, and each later condition is
compared with the first by a paired t test across mice. Optionally (`G.matchInstances`), the comparison is
repeated with the same number of events from each mouse in both conditions, taken evenly spaced through each
condition's events.

## Presentation to presentation

Each session is split into presentations, from the stimulus going in (`subject_in`) to it coming out
(`subject_out`). For each, the latency to the first contact and the response to that presentation's
investigation bouts are measured. The response on presentation k is paired with the latency on presentation k+1,
and per-mouse averages of both are taken in each condition; both are tested by Pearson correlation.
Presentations with no contact are given a fixed latency (`K.censorMode`).

## License

MIT
