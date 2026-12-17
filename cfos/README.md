# Whole-brain c-Fos mapping

Code for the iDISCO+ light-sheet c-Fos analysis of Fig. 2 and Extended Data Fig. 2: from light-sheet volumes to
regional c-Fos+ densities, the within-brain normalisation and region statistics, and the data behind each panel.

## Example: the statistics from the paper's region tables

The per-brain region tables (stage 4 output, threshold k = 7) are in `data/region_tables/`, so stages 5–6 run
without the images:

```
pip install -r requirements.txt
python 05_statistics/region_density.py
python 05_statistics/within_brain_z.py
python 05_statistics/division_enrichment.py
python 06_figure/panel_tables.py
python 06_figure/division_plots.py
python 06_figure/atlas_maps.py
```

Results are written to `analysis/` (under `IDISCO_ROOT`, if set). The Allen atlas is downloaded by BrainGlobe on
first use. `06_figure/voxel_maps.py` needs the per-brain density volumes written by stage 4, which are not
included here because of their size.

## Based on published methods

The pipeline was adapted from the whole-brain Fos pipeline of Zimmerman et al. 2025 (*Nature* 642, 700–709;
code: github.com/cazimmerman/cta). Borrowed steps are cited where they are used:

| Step | Source |
|---|---|
| Clearing and immunolabelling | iDISCO+ (Renier et al. 2014 *Cell* 159, 896; Renier et al. 2016 *Cell* 165, 1789) |
| Stitching | BigStitcher (Hörl et al. 2019 *Nat. Methods* 16, 870) in Fiji (Schindelin et al. 2012) |
| Atlas | Allen Mouse Brain CCFv3, 25 µm (Wang et al. 2020 *Cell* 181, 936), through the BrainGlobe Atlas API (Claudi et al. 2020) |
| Registration | elastix (Klein et al. 2010; Shamonin et al. 2014) through itk-elastix |
| Landmark correction | point-pair model of BigWarp (Bogovic et al. 2016), as a Gaussian radial-basis displacement |
| Cell detection | the cell-detection steps of ClearMap (Renier et al. 2016; Kirst et al. 2020 *Cell* 180, 780), implemented with SciPy and scikit-image so that parameters are in microns |
| Region merging, voxel-map display, 10% FDR | Zimmerman et al. 2025 |
| FDR procedure | two-stage Benjamini–Krieger–Yekutieli (Benjamini, Krieger & Yekutieli 2006 *Biometrika* 93, 491) |

Differences from Zimmerman et al.: detection parameters in microns, so brains imaged at different voxel sizes
are handled alike, and an optional batch term in every model; detection candidates stored with their
signal-to-noise and the threshold chosen against hand counts, with no neural-network artefact filter; a manual
landmark correction of each registration; one hemisphere per brain; and a within-brain normalisation with an
ordinary least-squares model in place of their negative binomial GLMM.

## Your own brains

Two files describe a study; the ones here are those of the paper.

**`data/brains.csv`**, one row per brain:

| Column | |
|---|---|
| `brain`, `group` | name and experimental group (any names; the groups must be listed in `study.json`) |
| `batch` | optional covariate, e.g. an imaging session or clearing batch; blank if not needed |
| `included` | `yes` / `no` |
| `hemisphere` | `left` or `right`, the side analysed |
| `voxel_x_um`, `voxel_y_um`, `voxel_z_um` | voxel size of the volumes (z = light-sheet step) |
| `orientation` | three-letter BrainGlobe code if not the default `sar` (axis 0 dorsal→ventral, 1 anterior→posterior, 2 right→left) |
| `raw_file` | unstitched acquisition, for stage 1 |
| `reference_file`, `signal_file` | stitched autofluorescence and c-Fos volumes (TIFF or CZI); blank = `processed/<brain>/fused/<brain>_reference.tif` / `_signal.tif`, where stage 1 writes them |
| `reference_channel`, `signal_channel` | channel index in a multichannel file (defaults 0 and 1) |

Paths are absolute or relative to `IDISCO_ROOT`.

**`data/study.json`**: the groups and which one is the reference (`reference_group`); the covariates (`batch`);
the contrasts, as weights on group means; the FDR level and detection threshold; the region filters, merged
regions, and planned regions (left out of the normalisation); a region family tested as its own FDR family (here
the amygdala, which the Allen atlas splits across three divisions); the division-enrichment and permutation
settings; and the contrasts and section levels drawn in the figure panels. Point `IDISCO_BRAINS` and
`IDISCO_STUDY` at other files to use them without editing these.

## Layout and run order

| Stage | Script | Output (`processed/<brain>/`) |
|---|---|---|
| 1 stitch | `01_stitch/stitch.sbatch` (BigStitcher macros); skipped for volumes already stitched | `fused/<brain>_reference.tif`, `_signal.tif` |
| 2 register | `02_register/downsample.py` → `register.py` → `landmark_editor.py` (manual) | `downsampled/`, `registration/` |
| 3 detect | `03_detect/cell_metrics.py` → `detect.py`; `ground_truth_crops.py` → `score_ground_truth.py` (threshold choice) | `cells/<brain>_cells.npy` |
| 4 map cells | `04_cells_to_atlas/cells_to_atlas.py` | `cells/<brain>_regions_k7.csv`, `_density_k7.npy`, `_imaged_mask_25um.npy` |
| 5 statistics | `05_statistics/region_density.py` → `within_brain_z.py` → `division_enrichment.py` | `analysis/` |
| 6 figure | `06_figure/panel_tables.py`, `division_plots.py`, `voxel_maps.py`, `atlas_maps.py` | `analysis/panels/` |

Stages 2–4 run per brain (`python <script> <brain>`); stages 5–6 take no arguments.

- `cell_metrics.py` measures the axial extent of nuclei in each brain; `detect.py` reads it. `detect.py` keeps
  every candidate above a low floor with its signal-to-noise (`snr`), and `cells_to_atlas.py` applies the
  threshold (snr ≥ 7), so another threshold needs no re-detection.
- The threshold was chosen against hand counts: `ground_truth_crops.py` cuts crops from regions of different cell
  density, `score_ground_truth.py` scores detection against the counts at each threshold.
- `landmark_editor.py` (napari) places landmark pairs that correct a registration; they are stored in
  `registration/<brain>_manual_landmarks.json` and applied by `transform_points.py` / `correction.py`.

## Running on a SLURM cluster

Stitching, downsampling and detection of full-resolution volumes are run as SLURM jobs. Edit
`cluster_config.sh` (storage and scratch folders, how to activate the Python environment, how to start Fiji),
then, from the `cfos/` folder:

```
mkdir -p logs
sbatch 01_stitch/stitch.sbatch <brain> all          # or ./01_stitch/submit_batch.sh all
sbatch 02_register/downsample.sbatch <brain>
sbatch 03_detect/detect.sbatch <brain>
```

Add a partition or account with `sbatch -p` / `-A`. On clusters with an old glibc, install binary wheels built
for it, e.g. `pip install --only-binary=:all: "numpy<2" "scipy<1.12" "scikit-image<0.23"`. Registration, the
landmark editor and stages 4–6 run on a workstation.

## Figure panels

| Panel | Made by | Data (`analysis/`) |
|---|---|---|
| Fig. 2c | `voxel_maps.py` | `panels/voxel_maps.npz` |
| Fig. 2d | Prism, from `panel_tables.py` | `panels/family_per_brain.csv`, `family_group_means.csv` |
| Fig. 2e | Prism, from `panel_tables.py` | `panels/family_contrasts.csv` |
| Fig. 2f | `atlas_maps.py` (cropped) | `panels/atlas_maps.npz`, `atlas_map_values.csv` |
| Extended Data Fig. 2a | Prism, from `panel_tables.py` | `panels/top_list_bars.csv`, `top_list_density_per_brain.csv` |
| Extended Data Fig. 2b, c | `division_plots.py` | `division_enrichment.csv`, `top50_exp_pup.csv`, `top50_naive_pup.csv` |
| Supplementary Table 2 | `within_brain_z.py` | `region_stats.csv` |
| text (permutation test) | `division_enrichment.py` | `pup_permutation_enrichment.csv` |

`panels/heatmap.csv` holds the model % change of every region for the contrasts in `figures.heatmap` of
`study.json`.
