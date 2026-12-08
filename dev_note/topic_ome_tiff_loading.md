# OME-TIFF and Data Loading

## Context
OME-TIFF support adds a parallel data-loading path while preserving the existing folder-per-FOV layout. The notes capture detection, lazy loading, pyramid level selection, and frame-aware access.

## Key decisions
- Automatically detect OME-TIFF datasets and keep the legacy folder layout unchanged.
- Use `OMEFovWrapper` to keep channel access lazy and downsample-aware.
- Prefer coarse pyramid levels that meet the requested downsample to avoid over-fetching.
- Include frame-aware access for stacked OME files and cache slices by frame index.
- Zarr-backed images (SpatialData image elements, plain OME-Zarr) reuse the same wrapper: `ZarrFovWrapper` (`ueler/spatialdata_backend.py`) subclasses `OMEFovWrapper`, replacing only construction (Dask levels instead of a TIFF series), `_get_level_array` and `close`. Level scales come from each level's y size relative to level 0, so a pyramid need not halve per level; the viewer's `isinstance(..., OMEFovWrapper)` checks cover it. See `dev_note/issue_tracking/spatialdata_backend.md`.

## Current status
- OME-TIFF detection is supported for `.ome.tif(f)` and suffix-less OME TIFFs.
- Lazy loading is frame-aware and respects downsample factors across pyramid levels.
- Keyframe compatibility and memory-usage regressions are addressed with fallbacks and lazy max computations.
- OME-specific rendering and viewport alignment fixes are covered by regression tests.
- SpatialData stores and OME-Zarr images open through `run_viewer_spatialdata` (optional `spatialdata` extra, Python 3.12), read-only.

## Open items
- Continue monitoring large-stack performance and metadata edge cases.
- Document any UI exposure for frame selection once it is surfaced.

## Related GitHub issues
- https://github.com/HartmannLab/UELer/issues/60
- https://github.com/HartmannLab/UELer/issues/63

## Key source links
- [dev_note/ome_tiff_loading.md](dev_note/ome_tiff_loading.md)
