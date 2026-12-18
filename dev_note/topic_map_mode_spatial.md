# Map Mode and Spatial Navigation

## Context
Map mode stitches multiple FOVs into a single composite view and introduces spatial navigation challenges for plugins that assume per-FOV coordinates. The notes cover map descriptor ingestion, viewport stitching, cache behavior, and map-aware selection/hover behavior.

## Key decisions
- Use a `VirtualMapLayer` to render stitched tiles, reusing existing single-FOV rendering paths.
- Keep map mode gated behind `ENABLE_MAP_MODE` and preserve single-FOV behavior when disabled.
- Resolve FOV-local coordinates into stitched-map pixels for selection and navigation without mutating underlying data tables.
- Keep a dedicated stitched-tile cache keyed by channel and overlay state to avoid stale renders.
- A descriptor may list FOVs the base folder does not hold (a cohort-wide slide export opened against a subset). `_initialize_map_descriptors` filters each descriptor against `available_fovs` through `_drop_unavailable_map_fovs`: missing FOVs are dropped with one `[Map mode]` warning per map, and a map left empty is dropped entirely. As a second line of defence, `load_fov` raises `FileNotFoundError` rather than caching a `None` channel struct, and `_render_fov_region` turns that into a blank tile, so one unrenderable tile never aborts the whole map view.
- Orientation: descriptor `centerPointMicrons.y` grows upward on the slide, while canvas rows grow downward (`origin='upper'`). `VirtualMapLayer._build_tile_index` mirrors each tile's `y_min_um`/`y_max_um` about the map's vertical extent (`y' = y_min + y_max − y`) so the top of the slide is drawn at the top. Bounds are unchanged, and the pixel content inside a tile is never flipped. All downstream code must read tile y from `MapTileGeometry`, never from `MapFOVSpec.center_um`, or it will reintroduce the mirror.

- Pixel annotations: in map mode the FOV selector is disabled and stale, so **Annotation:** must not read it. `_annotation_scope_fovs` returns the active map's tiles in map mode (the selector's FOV otherwise), and the annotation list, reload and metadata use it; the names come from the annotation folders' file names as well as the cache, because tiles load only when drawn. Map activation, map switch and deactivation refresh the list (`_refresh_annotations_for_scope`), and `_reload_annotations` clears the tile cache, because the cache key holds the layer's name and palette, not its pixels.

## Current status
- Descriptor parsing, map-mode activation, and stitched rendering are implemented with regression coverage.
- Map mode handles large canvas activation without allocating full-size buffers.
- Coordinate translation and reverse lookup are wired through `ImageMaskViewer` and `ImageDisplay` so tooltips, highlights, and plugin navigation remain map-aware.
- Navigation stack reset and viewport offset fixes address black-canvas and reset regressions.

## Open items
- Keep map-mode UI and export behavior aligned with the stitched render pipeline.
- Validate any new plugin interactions against stitched coordinate helpers.

## Related GitHub issues
- https://github.com/HartmannLab/UELer/issues/3
- https://github.com/HartmannLab/UELer/issues/58
- https://github.com/HartmannLab/UELer/issues/59
- https://github.com/HartmannLab/UELer/issues/62

## Key source links
No remaining standalone notes; map mode details are consolidated in this topic summary.
