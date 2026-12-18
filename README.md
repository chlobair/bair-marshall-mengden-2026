# Neural circuit plasticity transforms infant neglect into maternal care

Analysis code for the paper, in four pipelines. Each folder has its own README with the
requirements, the run order, and what goes in and comes out.

- **`cfos/`** — whole-brain c-Fos mapping: iDISCO+ light-sheet volumes through to regional densities and statistics
- **`photometry/`** — fiber photometry aligned to video-scored behavior, compared between conditions
- **`section-atlas-registration/`** — coronal sections registered to the Allen atlas, with cell counts and fiber placements
- **`behavior-annotator/`** — keyboard-driven scoring of behavior bouts in video

The c-Fos pipeline is adapted from [Zimmerman et al. 2025](https://github.com/cazimmerman/cta)
and is designed to run on a SLURM cluster.

The two tools are also kept as standalone repositories:
[section-atlas-registration](https://github.com/chlobair/section-atlas-registration) and
[video-behavior-annotator](https://github.com/chlobair/video-behavior-annotator).

Data: [link]

bioRxiv: [link]

Nature: [link]
