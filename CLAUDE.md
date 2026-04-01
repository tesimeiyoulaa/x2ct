# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A 3-stage Python pipeline for processing 4D tomoscopy data from AG10 alloy solidification experiments. Input is a time series of uint16 TIFF stacks (280×528×528 voxels, ~300 frames) from synchrotron tomoscopy. Output is DRR projections for visualization and reconstruction.

## Running the Scripts

All three scripts share a common CLI pattern: `--frame XXXXX` for a single frame, `--all` for batch processing.

**Stage 1 — Artifact removal:**
```bash
python 326_volume_cleaning.py --frame 01650
python 326_volume_cleaning.py --all
python 326_volume_cleaning.py --mode diff_positive --all
python 326_volume_cleaning.py --no-ring --no-radial --no-vis --all
```

**Stage 2 — Format conversion (TIFF → MHA):**
```bash
python tiff_to_mha.py --frame 01800
python tiff_to_mha.py --all --spacing 3.5
python tiff_to_mha.py --inspect /path/to/file.mha
```

**Stage 3 — DRR projection generation:**
```bash
python dendrite_drr_projection.py --frame 01800
python dendrite_drr_projection.py --all --angles 0 90 45 135
```

All scripts accept `--input-dir` and `--output-dir` to override default paths.

## Architecture

Three scripts form a linear pipeline; each stage consumes the output of the previous:

```
Raw TIFF (uint16)
    → 326_volume_cleaning.py → cleaned float32 TIFF  (clean_volumes/)
    → tiff_to_mha.py         → MHA with spatial metadata
    → dendrite_drr_projection.py → PNG + float32 NPY projections
```

Data is organized into per-frame directories: `frame_XXXXX/`.

### Stage 1: `326_volume_cleaning.py`
Class-based pipeline orchestrated by `VolumeCleaner`:
1. **`LiquidReferenceBuilder`** — averages first 5 frames to compute a liquid-phase reference volume
2. **`SampleMaskExtractor`** — thresholds at 25,000 (uint16), fills, and erodes to isolate the sample
3. **`RingArtifactCorrector`** — radial median filtering (51-pixel width) to remove ring artifacts
4. **`RadialNonuniformityCorrector`** — corrects beam hardening using 30 radial bins
5. **`VolumeOutputBuilder`** — produces 3 output modes: `diff` (target − liquid_ref), `diff_positive` (max(0, −diff)), `raw_clean` (masked raw)
6. **`VisualizationGenerator`** — saves PNG + NPY slices for validation

### Stage 2: `tiff_to_mha.py`
`TiffToMhaConverter` wraps SimpleITK to attach spatial metadata: voxel spacing (default 2.75 μm = 0.00275 mm), centered origin, identity direction matrix.

### Stage 3: `dendrite_drr_projection(1).py`
`DendriteDRRProjector` calls the `plastimatch` CLI as a subprocess for each (frame, angle) pair. Parameters: SAD 10000 mm, SID 10500 mm, 528×528 detector, uniform ray-tracing algorithm. Converts PFM output to PNG/NPY and generates a preview montage.

## Dependencies

No `requirements.txt` — install manually:
```
numpy scipy scikit-image tifffile matplotlib opencv-python SimpleITK
```
`plastimatch` binary must be installed at `/usr/bin/plastimatch` for Stage 3.

## Key Constants (Stage 1)

| Parameter | Value | Location |
|---|---|---|
| Sample threshold | 25,000 (uint16) | `CleaningConfig` |
| Ring filter width | 51 px | `CleaningConfig` |
| Radial correction bins | 30 | `CleaningConfig` |
| Liquid reference frames | first 5 | `LiquidReferenceBuilder` |
| Voxel spacing | 0.00275 mm | `CleaningConfig` / `ConvertConfig` |
| Default frame range | 1680–1800 | each script's `Config` |

## Notes

- Batch mode (--all) catches per-frame exceptions and continues; check `cleaning_log.txt` for failures.
- Code comments are in Chinese.
- No tests or linting configuration present.
