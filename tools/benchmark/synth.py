"""Generate synthetic multiplexed-imaging datasets for benchmarking UELer.

The layout is UELer's local folder mode::

    <out>/images/<fov>/<channel>.tiff     one uint16 image per channel
    <out>/masks/<fov>_whole_cell.tiff     int32 label mask
    <out>/cell_table.csv                  one row per cell: fov, label, centroids, area, cell_type, mean per channel
    <out>/cell_table.parquet              the same table as Parquet
    <out>/cell_table.h5ad                 the same table as AnnData: markers in X, the rest in obs

The three table files hold the same cells, so a table-load benchmark compares
formats on equal content. ``--preset`` picks one of the named sizes in
``PRESETS`` (S, M, L), which the benchmark plan refers to.

Images are cell-like rather than noise: each cell is a soft blob whose brightness
per channel is drawn from a per-channel expression profile, over a low background
with Poisson-like noise. Noise-only images compress badly and would inflate the
PNG payloads ipympl sends to the browser, so they would overstate transfer cost.

Masks are a Voronoi tessellation of the cell seeds clipped to a cell radius, so
cells touch the way segmented tissue does and outline rendering has realistic work.

Images with an edge above ``TILE`` px (whole-slide sizes) are built in tiles, so
generating them needs a few times the image's own size in memory rather than
twenty times. A tile is computed with a margin wider than the cell radius and
the blur, so its labels and pixels are the ones the whole image would give; only
the random noise is drawn tile by tile.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


#: Named dataset sizes. Total cells: S 12 000, M 250 000, L 1 000 000. Image
#: edges shrink as the FOV count grows so L stays a few GB on disk; cells per FOV
#: stay in the range a real MIBI or IMC field holds.
PRESETS = {
    "S": dict(n_fovs=4, size=1024, n_channels=10, cells_per_fov=3000),
    "M": dict(n_fovs=50, size=1024, n_channels=10, cells_per_fov=5000),
    "L": dict(n_fovs=500, size=512, n_channels=10, cells_per_fov=2000),
}

#: Cell types assigned by the highest-expressed marker group, so a categorical
#: column exists to colour, filter and select by.
CELL_TYPES = ("tumor", "T cell", "B cell", "macrophage", "stroma")


def _cell_seeds(rng, size, n_cells):
    return rng.uniform(4, size - 4, size=(n_cells, 2))


def _label_mask(seeds, size, radius):
    """Voronoi labels clipped to *radius* pixels around each seed."""
    from scipy import ndimage

    seed_img = np.zeros((size, size), dtype=bool)
    ys = np.clip(seeds[:, 0].astype(int), 0, size - 1)
    xs = np.clip(seeds[:, 1].astype(int), 0, size - 1)
    seed_img[ys, xs] = True
    dist, (iy, ix) = ndimage.distance_transform_edt(~seed_img, return_indices=True)
    seed_id = np.zeros((size, size), dtype=np.int32)
    seed_id[ys, xs] = np.arange(1, len(seeds) + 1, dtype=np.int32)
    labels = seed_id[iy, ix]
    labels[dist > radius] = 0
    return labels


#: Images with a larger edge are generated in tiles of this edge (see the module docstring).
TILE = 16384


def _tiles(size, tile):
    for y0 in range(0, size, tile):
        for x0 in range(0, size, tile):
            yield y0, min(y0 + tile, size), x0, min(x0 + tile, size)


def _label_mask_tiled(seeds, size, radius, tile=TILE):
    """``_label_mask`` tile by tile: each tile sees every seed within *radius* of it, so labels match."""
    from scipy import ndimage

    labels = np.zeros((size, size), dtype=np.int32)
    margin = int(np.ceil(radius)) + 2
    ys_all = np.clip(seeds[:, 0].astype(int), 0, size - 1)
    xs_all = np.clip(seeds[:, 1].astype(int), 0, size - 1)
    ids_all = np.arange(1, len(seeds) + 1, dtype=np.int32)
    for y0, y1, x0, x1 in _tiles(size, tile):
        ry0, ry1, rx0, rx1 = max(0, y0 - margin), min(size, y1 + margin), max(0, x0 - margin), min(size, x1 + margin)
        inside = (ys_all >= ry0) & (ys_all < ry1) & (xs_all >= rx0) & (xs_all < rx1)
        ys, xs, ids = ys_all[inside] - ry0, xs_all[inside] - rx0, ids_all[inside]
        shape = (ry1 - ry0, rx1 - rx0)
        if not len(ids):
            continue
        seed_img = np.zeros(shape, dtype=bool)
        seed_img[ys, xs] = True
        seed_id = np.zeros(shape, dtype=np.int32)
        seed_id[ys, xs] = ids
        dist, (iy, ix) = ndimage.distance_transform_edt(~seed_img, return_indices=True)
        region = seed_id[iy, ix]
        region[dist > radius] = 0
        labels[y0:y1, x0:x1] = region[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0]
    return labels


def _channel_image_tiled(rng, labels, n_cells, expression, size, tile=TILE):
    """``_channel_image`` tile by tile, with a margin wider than the blur's reach."""
    from scipy import ndimage

    lut = np.concatenate([[0.0], expression]).astype(np.float32)
    out = np.empty((size, size), dtype=np.uint16)
    margin = 8  # gaussian_filter reaches 4 sigma = 6 px
    for y0, y1, x0, x1 in _tiles(size, tile):
        ry0, ry1, rx0, rx1 = max(0, y0 - margin), min(size, y1 + margin), max(0, x0 - margin), min(size, x1 + margin)
        img = ndimage.gaussian_filter(lut[labels[ry0:ry1, rx0:rx1]], sigma=1.5)[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0]
        img += 5.0  # background
        out[y0:y1, x0:x1] = np.clip(rng.poisson(img), 0, 65535)
    return out


def _channel_image(rng, labels, n_cells, expression, size):
    """Smooth cell-like image: per-cell intensity painted into the mask, blurred, plus noise."""
    from scipy import ndimage

    lut = np.concatenate([[0.0], expression]).astype(np.float32)
    img = lut[labels]
    img = ndimage.gaussian_filter(img, sigma=1.5)
    img += 5.0  # background
    img = rng.poisson(img).astype(np.float32)
    return np.clip(img, 0, 65535).astype(np.uint16)


def _write_tables(out, df, channels):
    """CSV, Parquet and h5ad versions of the same table."""
    df.to_csv(out / "cell_table.csv", index=False)
    try:
        df.to_parquet(out / "cell_table.parquet", index=False)
    except ImportError:  # no pyarrow/fastparquet: skip the format, say so in dataset.json
        return ["csv"]
    formats = ["csv", "parquet"]
    try:
        import anndata
    except ImportError:
        return formats
    obs = df.drop(columns=list(channels)).copy()
    obs.index = [f"{f}_{l}" for f, l in zip(obs["fov"], obs["label"])]
    obs["cell_type"] = obs["cell_type"].astype("category")
    adata = anndata.AnnData(X=df[list(channels)].to_numpy(dtype=np.float32), obs=obs)
    adata.var_names = list(channels)
    adata.obsm["spatial"] = df[["centroid-1", "centroid-0"]].to_numpy()
    adata.write_h5ad(out / "cell_table.h5ad")
    return formats + ["h5ad"]


def generate(out, *, n_fovs=4, size=1024, n_channels=5, cells_per_fov=3000, compression="zlib", seed=0):
    import pandas as pd
    import tifffile

    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    # Cell radius chosen so the requested cell count roughly tiles the field.
    radius = max(3.0, 0.6 * size / np.sqrt(cells_per_fov))
    channels = [f"marker{c:02d}" for c in range(n_channels)]
    frames = []
    t0 = time.perf_counter()
    for f in range(n_fovs):
        fov = f"fov{f:04d}"
        (out / "images" / fov).mkdir(exist_ok=True)
        seeds = _cell_seeds(rng, size, cells_per_fov)
        tiled = size > TILE
        labels = (_label_mask_tiled if tiled else _label_mask)(seeds, size, radius)
        # Above 4 GB a classic TIFF cannot address the file; an int32 mask of a whole slide gets there.
        bigtiff = labels.nbytes >= 2**32 - 2**25
        tifffile.imwrite(out / "masks" / f"{fov}_whole_cell.tiff", labels, compression=compression, bigtiff=bigtiff)
        means = {}
        for ch in channels:
            # Bimodal expression: a positive fraction per marker, the rest dim.
            positive = rng.random(cells_per_fov) < rng.uniform(0.1, 0.5)
            expression = np.where(positive, rng.gamma(4.0, 40.0, cells_per_fov), rng.gamma(1.5, 5.0, cells_per_fov))
            image = (_channel_image_tiled if tiled else _channel_image)(rng, labels, cells_per_fov, expression, size)
            tifffile.imwrite(out / "images" / fov / f"{ch}.tiff", image, compression=compression)
            del image
            means[ch] = expression
        area = np.bincount(labels.ravel(), minlength=cells_per_fov + 1)[1 : cells_per_fov + 1]
        stacked = np.stack([means[ch] for ch in channels], axis=1)
        groups = np.array_split(np.arange(n_channels), len(CELL_TYPES))
        scores = np.stack([stacked[:, g].mean(axis=1) if len(g) else np.zeros(cells_per_fov) for g in groups], axis=1)
        frame = pd.DataFrame({
            "fov": fov,
            "label": np.arange(1, cells_per_fov + 1),
            "centroid-0": seeds[:, 0],
            "centroid-1": seeds[:, 1],
            "area": area,
            "cell_type": np.asarray(CELL_TYPES)[scores.argmax(axis=1)],
        })
        for ch in channels:
            frame[ch] = means[ch].astype(np.float64)
        frames.append(frame)
    formats = _write_tables(out, pd.concat(frames, ignore_index=True), channels)
    spec = dict(n_fovs=n_fovs, size=size, n_channels=n_channels, cells_per_fov=cells_per_fov, compression=compression, seed=seed, total_cells=n_fovs * cells_per_fov, table_formats=formats, generate_seconds=round(time.perf_counter() - t0, 2))
    (out / "dataset.json").write_text(json.dumps(spec, indent=2))
    return spec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", help="output directory")
    p.add_argument("--preset", choices=sorted(PRESETS), help="a named size (overrides --fovs/--size/--channels/--cells)")
    p.add_argument("--fovs", type=int, default=4)
    p.add_argument("--size", type=int, default=1024, help="image edge length in pixels")
    p.add_argument("--channels", type=int, default=5)
    p.add_argument("--cells", type=int, default=3000, help="cells per FOV")
    p.add_argument("--compression", default="zlib", help="tifffile compression, or 'none'")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    size = PRESETS[a.preset] if a.preset else dict(n_fovs=a.fovs, size=a.size, n_channels=a.channels, cells_per_fov=a.cells)
    spec = generate(a.out, **size, compression=None if a.compression == "none" else a.compression, seed=a.seed)
    if a.preset:
        spec["preset"] = a.preset
        (Path(a.out) / "dataset.json").write_text(json.dumps(spec, indent=2))
    print(json.dumps(spec, indent=2))


if __name__ == "__main__":
    main()
