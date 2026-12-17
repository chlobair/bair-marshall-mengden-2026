# Code related to the paper "Neural circuit plasticity transforms infant neglect into maternal care"


This repository contains:
- `cfos/`: the whole-brain c-Fos pipeline (iDISCO+ light-sheet volumes → stitching → atlas registration → cell detection → regional densities → statistics and figure data)
- pipeline was adapted from Zimmerman et al. 2025 (https://github.com/cazimmerman/cta) and designed to run on a SLURM cluster
- `section-atlas-registration/`: napari tools for registering coronal histology sections to the Allen atlas, counting labelled cells in and around a brain region, and mapping optic fiber placements
- `behavior-annotator/`: a keyboard-driven tool for scoring behavior bouts in video

Each folder has its own README with the run order, inputs and outputs. The two tools are also kept as standalone repositories: https://github.com/chlobair/section-atlas-registration and https://github.com/chlobair/video-behavior-annotator


The c-Fos pipeline requires Python 3.13 and the packages in `cfos/requirements.txt`, including:
- elastix, through itk-elastix (https://github.com/InsightSoftwareConsortium/ITKElastix)
- BrainGlobe Atlas API, for the Allen CCFv3 (https://github.com/brainglobe/brainglobe-atlasapi)
- napari, for the landmark editor (https://github.com/napari/napari)
- Fiji (https://fiji.sc) with BigStitcher (https://github.com/PreibischLab/BigStitcher), for stitching


The section registration tools require:
- napari (https://github.com/napari/napari)
- BrainGlobe Atlas API (https://github.com/brainglobe/brainglobe-atlasapi)


The behavior annotator requires:
- OpenCV (https://github.com/opencv/opencv-python)
- decord (https://github.com/dmlc/decord)


Data: [link]


bioRxiv: [link]


Nature: [link]
