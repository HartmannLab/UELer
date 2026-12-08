"""Pixel clustering: classify every pixel of one or more FOVs, no segmentation needed.

The method follows Pixie (ark-analysis): each channel is divided by its 99th
percentile, pixels whose summed signal is below the 5th percentile are dropped,
each channel is blurred (Gaussian, sigma 2), each pixel is divided by its summed
signal, each channel is divided by its 99.9th percentile, a self-organising map
(pyFlowSOM, 10 x 10) is trained on a 10 % pixel sample, every pixel is assigned to
its nearest SOM node (Euclidean, computed with a matrix product), and the node profiles are grouped into classes by
hierarchical clustering of their z-scored, capped means.

Unlike Pixie, no pixel table is written. Each FOV is read tile by tile, with a
margin wide enough for the blur, three times: once for the percentiles, once for
the training sample, once to assign every pixel. What is kept is a node image
per FOV (``uint16``, 0 = dropped pixel), the node profiles, and a node -> class
lookup; a class image is ``lut[node_image]``, so regrouping the nodes into
different classes rewrites the class images without recomputing anything.

Results are written to a folder the Pixel annotations layer reads::

    <out_dir>/<fov>_<name>.tiff       class image (uint16, 0 = no class)
    <out_dir>/<name>/nodes/<fov>.tiff node image (uint16, 0 = dropped)
    <out_dir>/<name>/model.json       channels, parameters, percentiles, SOM
                                      weights, node profiles, lookup, class names

For a viewer, :func:`cluster_viewer_pixels` reads the FOVs through the same
reader as the SpatialData export and writes under the dataset's settings folder.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "PixelClusterParams",
    "PixelClusterResult",
    "ResultStore",
    "STORAGE_DIR",
    "assign_pixels",
    "class_profiles",
    "cluster_pixels",
    "cluster_viewer_pixels",
    "compute_statistics",
    "draw_sample",
    "metacluster",
    "nearest_nodes",
    "pixel_annotation_dir",
    "preprocess_block",
    "train_som",
    "viewer_opener",
]

FORMAT_VERSION = 1
STORAGE_DIR = "pixel_annotations"
MODEL_FILE = "model.json"
NODES_DIR = "nodes"

#: ``opener(fov) -> (arrays, close)``: the FOV's 2-D channel arrays, in the order
#: of ``PixelClusterParams.channels``, and a function to release them.
Opener = Callable[[str], Tuple[Sequence, Callable[[], None]]]
#: ``progress(stage, done, total, fov)``; stages are "statistics", "sample", "assign".
Progress = Callable[[str, int, int, str], None]

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_PYFLOWSOM_HINT = (
    "Pixel clustering needs the pyFlowSOM package. Install it with "
    "`pip install --no-deps pyFlowSOM`: its metadata asks for numpy<2, which would "
    "downgrade numpy, but it runs on numpy 2."
)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class PixelClusterParams:
    """Settings of one pixel clustering run. The defaults are Pixie's."""

    channels: Tuple[str, ...]
    blur_sigma: float = 2.0
    #: Step 1: each channel is divided by this quantile of its non-zero pixels
    #: (per FOV, then averaged over FOVs).
    channel_quantile: float = 0.99
    #: Step 2: pixels whose blurred summed signal is not above this quantile of
    #: the unblurred summed signal (per FOV, averaged over FOVs) are dropped.
    threshold_quantile: float = 0.05
    #: Step 5: after row normalisation, each channel is divided by this quantile
    #: of its non-zero values before the SOM.
    post_quantile: float = 0.999
    #: Fraction of the kept pixels drawn for training, capped at ``max_train_pixels``.
    subset_fraction: float = 0.1
    max_train_pixels: int = 1_000_000
    xdim: int = 10
    ydim: int = 10
    #: Passes over the training sample (Pixie's ``num_passes``).
    rlen: int = 1
    alpha_start: float = 0.05
    alpha_end: float = 0.01
    seed: int = 42
    #: Side of the square tiles a FOV is processed in. 512 keeps the working
    #: memory near 0.6 GB for 40 channels and is no slower than larger tiles.
    tile_size: int = 512
    #: Per FOV, at most this many pixels are read for the step-1 percentiles; a
    #: larger FOV is sampled uniformly. Exact for FOVs up to 2000 x 2000.
    stats_max_pixels: int = 4_000_000
    #: Pixels kept, over all FOVs, to estimate the step-2 threshold.
    threshold_sample: int = 1_000_000

    def __post_init__(self) -> None:
        self.channels = tuple(str(c) for c in self.channels)
        if not self.channels:
            raise ValueError("choose at least one channel")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("a channel is listed twice")
        for label, q in (
            ("channel_quantile", self.channel_quantile),
            ("threshold_quantile", self.threshold_quantile),
            ("post_quantile", self.post_quantile),
        ):
            if not 0.0 <= q <= 1.0:
                raise ValueError(f"{label} must be between 0 and 1, not {q}")
        if not 0.0 < self.subset_fraction <= 1.0:
            raise ValueError("subset_fraction must be in (0, 1]")
        if self.blur_sigma < 0:
            raise ValueError("blur_sigma cannot be negative")
        if self.xdim < 1 or self.ydim < 1 or self.xdim * self.ydim > 65535:
            raise ValueError("the SOM must have between 1 and 65535 nodes")
        if self.tile_size < 16:
            raise ValueError("tile_size must be at least 16")

    @property
    def n_nodes(self) -> int:
        return int(self.xdim * self.ydim)

    @property
    def halo(self) -> int:
        """Margin read around each tile: the reach of ``ndimage.gaussian_filter``."""
        return int(4.0 * float(self.blur_sigma) + 0.5) if self.blur_sigma > 0 else 0


# ---------------------------------------------------------------------------
# Tiles
# ---------------------------------------------------------------------------
def _shape_of(arrays: Sequence, fov: str) -> Tuple[int, int]:
    shapes = {tuple(int(s) for s in getattr(a, "shape", ())) for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"FOV '{fov}': channels have different sizes {sorted(shapes)}")
    shape = shapes.pop()
    if len(shape) != 2:
        raise ValueError(f"FOV '{fov}': expected 2-D channels, got shape {shape}")
    return shape


def _tiles(shape: Tuple[int, int], tile: int, halo: int) -> Iterator[Tuple[slice, slice, slice, slice]]:
    """``(inner_y, inner_x, outer_y, outer_x)``; outer = inner plus *halo*, clipped."""
    height, width = shape
    for y0 in range(0, height, tile):
        y1 = min(height, y0 + tile)
        for x0 in range(0, width, tile):
            x1 = min(width, x0 + tile)
            yield (
                slice(y0, y1),
                slice(x0, x1),
                slice(max(0, y0 - halo), min(height, y1 + halo)),
                slice(max(0, x0 - halo), min(width, x1 + halo)),
            )


def _read(arrays: Sequence, ys: slice, xs: slice) -> np.ndarray:
    """``(C, h, w)`` float32 block; Dask arrays are computed for this block only."""
    return np.stack([np.asarray(a[ys, xs], dtype=np.float32) for a in arrays])


def _rng(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), *[int(k) for k in keys]])


def _mean_or_one(values: np.ndarray) -> np.ndarray:
    """Mean over FOVs (axis 0), ignoring FOVs without a value; 1 where none has one."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    sums = np.where(finite, values, 0.0).sum(axis=0)
    out = np.divide(sums, counts, out=np.ones_like(sums), where=counts > 0)
    out[~(out > 0)] = 1.0
    return out


# ---------------------------------------------------------------------------
# Pass 1: percentiles and threshold
# ---------------------------------------------------------------------------
@dataclass
class Statistics:
    channel_norm: np.ndarray  # (C,)
    pixel_threshold: float
    shapes: Dict[str, Tuple[int, int]] = field(default_factory=dict)


def compute_statistics(
    fovs: Sequence[str], opener: Opener, params: PixelClusterParams, progress: Optional[Progress] = None
) -> Statistics:
    """Steps 1 and 2: per-channel scale and the summed-signal threshold."""
    n_channels = len(params.channels)
    per_fov_quantiles = np.full((len(fovs), n_channels), np.nan)
    raw_samples: List[np.ndarray] = []
    shapes: Dict[str, Tuple[int, int]] = {}
    per_fov_threshold_pixels = max(10_000, int(params.threshold_sample) // max(1, len(fovs)))

    for index, fov in enumerate(fovs):
        arrays, close = opener(fov)
        try:
            shape = _shape_of(arrays, fov)
            shapes[fov] = shape
            n_pixels = shape[0] * shape[1]
            stats_fraction = min(1.0, params.stats_max_pixels / n_pixels)
            threshold_fraction = min(1.0, per_fov_threshold_pixels / n_pixels)
            rng = _rng(params.seed, 1, index)
            positives: List[List[np.ndarray]] = [[] for _ in range(n_channels)]
            vectors: List[np.ndarray] = []
            for ys, xs, _, _ in _tiles(shape, params.tile_size, 0):
                block = _read(arrays, ys, xs)
                flat = block.reshape(n_channels, -1)
                if stats_fraction < 1.0:
                    picked = flat[:, rng.random(flat.shape[1]) < stats_fraction]
                else:
                    picked = flat
                for channel in range(n_channels):
                    values = picked[channel]
                    positives[channel].append(values[values > 0])
                take = rng.random(flat.shape[1]) < threshold_fraction
                vectors.append(flat[:, take].T)
            for channel in range(n_channels):
                values = np.concatenate(positives[channel])
                if values.size:
                    per_fov_quantiles[index, channel] = np.quantile(values, params.channel_quantile)
            raw_samples.append(np.concatenate(vectors) if vectors else np.zeros((0, n_channels), np.float32))
        finally:
            close()
        if progress is not None:
            progress("statistics", index + 1, len(fovs), fov)

    channel_norm = _mean_or_one(per_fov_quantiles)
    thresholds = []
    for sample in raw_samples:
        if sample.size:
            summed = (sample / channel_norm.astype(np.float32)).sum(axis=1)
            thresholds.append(float(np.quantile(summed, params.threshold_quantile)))
    pixel_threshold = float(np.mean(thresholds)) if thresholds else 0.0
    return Statistics(channel_norm=channel_norm, pixel_threshold=pixel_threshold, shapes=shapes)


# ---------------------------------------------------------------------------
# Preprocessing of one block
# ---------------------------------------------------------------------------
def preprocess_block(
    block: np.ndarray,
    inner: Tuple[slice, slice],
    params: PixelClusterParams,
    channel_norm: np.ndarray,
    pixel_threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Steps 1, 3, 4 and row normalisation on a ``(C, H, W)`` block with margin.

    *inner* locates the tile inside the block. Returns ``(keep, rows)``: a boolean
    mask over the tile's pixels in row-major order, and the row-normalised
    ``(n_kept, C)`` values of the kept pixels.
    """
    from scipy import ndimage

    scaled = block / channel_norm.astype(np.float32)[:, None, None]
    if params.blur_sigma > 0:
        for channel in range(scaled.shape[0]):
            scaled[channel] = ndimage.gaussian_filter(scaled[channel], sigma=params.blur_sigma)
    tile = scaled[:, inner[0], inner[1]]
    flat = tile.reshape(tile.shape[0], -1).T
    summed = flat.sum(axis=1)
    keep = (summed > pixel_threshold) & np.any(flat != 0, axis=1)
    rows = flat[keep] / summed[keep, None]
    return keep, rows


def _blocks(
    arrays: Sequence, shape: Tuple[int, int], params: PixelClusterParams, stats: Statistics
) -> Iterator[Tuple[slice, slice, np.ndarray, np.ndarray]]:
    halo = params.halo
    for ys, xs, oy, ox in _tiles(shape, params.tile_size, halo):
        block = _read(arrays, oy, ox)
        inner = (slice(ys.start - oy.start, ys.stop - oy.start), slice(xs.start - ox.start, xs.stop - ox.start))
        keep, rows = preprocess_block(block, inner, params, stats.channel_norm, stats.pixel_threshold)
        yield ys, xs, keep, rows


# ---------------------------------------------------------------------------
# Pass 2: training sample
# ---------------------------------------------------------------------------
def draw_sample(
    fovs: Sequence[str],
    opener: Opener,
    params: PixelClusterParams,
    stats: Statistics,
    progress: Optional[Progress] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """``(sample, post_norm)``: row-normalised training pixels and the step-5 scale."""
    n_channels = len(params.channels)
    per_fov_quantiles = np.full((len(fovs), n_channels), np.nan)
    samples: List[np.ndarray] = []
    for index, fov in enumerate(fovs):
        arrays, close = opener(fov)
        try:
            shape = stats.shapes.get(fov) or _shape_of(arrays, fov)
            rng = _rng(params.seed, 2, index)
            parts = []
            for _, _, _, rows in _blocks(arrays, shape, params, stats):
                if rows.shape[0]:
                    parts.append(rows[rng.random(rows.shape[0]) < params.subset_fraction])
            fov_sample = np.concatenate(parts) if parts else np.zeros((0, n_channels), np.float32)
        finally:
            close()
        for channel in range(n_channels):
            values = fov_sample[:, channel]
            values = values[values != 0]
            if values.size:
                per_fov_quantiles[index, channel] = np.quantile(values, params.post_quantile)
        samples.append(fov_sample)
        if progress is not None:
            progress("sample", index + 1, len(fovs), fov)

    sample = np.concatenate(samples) if samples else np.zeros((0, n_channels), np.float32)
    if sample.shape[0] > params.max_train_pixels:
        rng = _rng(params.seed, 3)
        sample = sample[np.sort(rng.choice(sample.shape[0], params.max_train_pixels, replace=False))]
    return sample, _mean_or_one(per_fov_quantiles)


# ---------------------------------------------------------------------------
# SOM
# ---------------------------------------------------------------------------
def _require_pyflowsom():
    try:
        from pyFlowSOM import map_data_to_nodes, som  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise ImportError(_PYFLOWSOM_HINT) from exc
    return som, map_data_to_nodes


def _som_input(rows: np.ndarray, post_norm: np.ndarray) -> np.ndarray:
    return np.asfortranarray(rows / post_norm, dtype=np.float64)


def nearest_nodes(nodes: np.ndarray, data: np.ndarray, chunk: int = 65536) -> np.ndarray:
    """1-based index of the nearest node (Euclidean) for each row of *data*.

    The same rule as ``pyFlowSOM.map_data_to_nodes``, computed as
    ``|n|^2 - 2 x.n`` with a matrix product, which is several times faster and
    does not depend on the data's distribution. Exact ties aside, the result is
    identical (checked against pyFlowSOM in the tests).
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    data = np.asarray(data, dtype=np.float64)
    out = np.empty(data.shape[0], dtype=np.int64)
    node_norms = (nodes * nodes).sum(axis=1)
    for start in range(0, data.shape[0], chunk):
        block = data[start:start + chunk]
        out[start:start + chunk] = (node_norms[None, :] - 2.0 * (block @ nodes.T)).argmin(axis=1) + 1
    return out


def train_som(sample: np.ndarray, post_norm: np.ndarray, params: PixelClusterParams) -> np.ndarray:
    """``(n_nodes, C)`` SOM weights trained on the step-5-scaled sample."""
    if sample.shape[0] < params.n_nodes:
        raise ValueError(
            f"only {sample.shape[0]} pixels are above the threshold, fewer than the "
            f"{params.n_nodes} SOM nodes; add FOVs, raise subset_fraction or use a smaller SOM"
        )
    som, _ = _require_pyflowsom()
    nodes = som(
        _som_input(sample, post_norm),
        xdim=params.xdim,
        ydim=params.ydim,
        rlen=params.rlen,
        alpha_range=(params.alpha_start, params.alpha_end),
        seed=params.seed,
    )
    return np.asarray(nodes, dtype=np.float64)


# ---------------------------------------------------------------------------
# Pass 3: assign every pixel
# ---------------------------------------------------------------------------
def assign_pixels(
    fovs: Sequence[str],
    opener: Opener,
    params: PixelClusterParams,
    stats: Statistics,
    post_norm: np.ndarray,
    nodes: np.ndarray,
    sink: Callable[[str, np.ndarray], None],
    progress: Optional[Progress] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Write each FOV's node image to *sink*; return per-node channel sums and counts.

    Node ids are 1-based (``pyFlowSOM``'s numbering), 0 marks a dropped pixel.
    Sums are of the row-normalised values, as Pixie's average files.
    """
    n_channels = len(params.channels)
    n_slots = nodes.shape[0] + 1
    sums = np.zeros((n_slots, n_channels), dtype=np.float64)
    counts = np.zeros(n_slots, dtype=np.int64)
    for index, fov in enumerate(fovs):
        started = time.perf_counter()
        arrays, close = opener(fov)
        try:
            shape = stats.shapes.get(fov) or _shape_of(arrays, fov)
            node_image = np.zeros(shape, dtype=np.uint16)
            for ys, xs, keep, rows in _blocks(arrays, shape, params, stats):
                if not rows.shape[0]:
                    continue
                ids = nearest_nodes(nodes, rows / post_norm)
                tile_ids = np.zeros(keep.shape[0], dtype=np.uint16)
                tile_ids[keep] = ids
                node_image[ys, xs] = tile_ids.reshape(ys.stop - ys.start, xs.stop - xs.start)
                counts += np.bincount(ids, minlength=n_slots)
                for channel in range(n_channels):
                    sums[:, channel] += np.bincount(ids, weights=rows[:, channel], minlength=n_slots)
        finally:
            close()
        sink(fov, node_image)
        logger.info(
            "[pixel clustering] assigned FOV '%s' (%d x %d) in %.1f s.",
            fov, shape[0], shape[1], time.perf_counter() - started,
        )
        if progress is not None:
            progress("assign", index + 1, len(fovs), fov)
    return sums, counts


# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
def metacluster(node_sums: np.ndarray, node_counts: np.ndarray, n_classes: int, cap: float = 3.0) -> np.ndarray:
    """``lut`` with ``lut[node] = class`` (1..k, largest class first; 0 for node 0 and unused nodes).

    The mean profile of each used node is z-scored per channel, clipped to
    ``[-cap, cap]`` and grouped by average-linkage hierarchical clustering.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    if n_classes < 1:
        raise ValueError("n_classes must be at least 1")
    node_counts = np.asarray(node_counts)
    lut = np.zeros(node_counts.shape[0], dtype=np.uint16)
    used = np.flatnonzero(node_counts[1:] > 0) + 1
    if used.size == 0:
        return lut
    profiles = node_sums[used] / node_counts[used, None]
    std = profiles.std(axis=0)
    std[std == 0] = 1.0
    scaled = np.clip((profiles - profiles.mean(axis=0)) / std, -cap, cap)
    if used.size <= n_classes:
        groups = np.arange(1, used.size + 1)
    else:
        groups = fcluster(linkage(scaled, method="average", metric="euclidean"), n_classes, criterion="maxclust")
    # Number the classes by size, largest first, so the numbering is stable
    # and readable regardless of the dendrogram's leaf order.
    sizes = {g: int(node_counts[used[groups == g]].sum()) for g in np.unique(groups)}
    order = sorted(sizes, key=lambda g: (-sizes[g], int(g)))
    renumber = {g: i + 1 for i, g in enumerate(order)}
    lut[used] = [renumber[g] for g in groups]
    return lut


def class_profiles(node_sums: np.ndarray, node_counts: np.ndarray, lut: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(means, counts)`` per class 1..k, rows in class order."""
    n_classes = int(lut.max()) if lut.size else 0
    sums = np.zeros((n_classes + 1, node_sums.shape[1]))
    counts = np.zeros(n_classes + 1, dtype=np.int64)
    np.add.at(sums, lut, node_sums)
    np.add.at(counts, lut, node_counts)
    means = np.divide(sums[1:], counts[1:, None], out=np.zeros_like(sums[1:]), where=counts[1:, None] > 0)
    return means, counts[1:]


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
class ResultStore:
    """Files of one named result under *root* (see the module docstring)."""

    def __init__(self, root, name: str):
        if not _NAME_RE.match(str(name)):
            raise ValueError(
                f"result name '{name}' may use only letters, digits, '_', '-' and '.', "
                "and must start with a letter or digit"
            )
        self.root = Path(root)
        self.name = str(name)

    @property
    def folder(self) -> Path:
        return self.root / self.name

    @property
    def model_path(self) -> Path:
        return self.folder / MODEL_FILE

    def node_path(self, fov: str) -> Path:
        return self.folder / NODES_DIR / f"{fov}.tiff"

    def class_path(self, fov: str) -> Path:
        return self.root / f"{fov}_{self.name}.tiff"

    def exists(self) -> bool:
        return self.model_path.exists()

    def clear(self) -> None:
        """Remove this result's files, and only those."""
        import shutil

        if self.model_path.exists():
            fovs = json.loads(self.model_path.read_text()).get("fovs", [])
            for fov in fovs:
                self.class_path(fov).unlink(missing_ok=True)
        if self.folder.exists():
            shutil.rmtree(self.folder)

    def write_nodes(self, fov: str, image: np.ndarray) -> None:
        import tifffile

        path = self.node_path(fov)
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path, image.astype(np.uint16, copy=False), compression="zlib")

    def read_nodes(self, fov: str) -> np.ndarray:
        import tifffile

        return tifffile.imread(self.node_path(fov))

    def write_classes(self, fovs: Sequence[str], lut: np.ndarray) -> None:
        import tifffile

        lut = np.asarray(lut, dtype=np.uint16)
        self.root.mkdir(parents=True, exist_ok=True)
        for fov in fovs:
            tifffile.imwrite(self.class_path(fov), lut[self.read_nodes(fov)], compression="zlib")

    def write_model(self, model: Mapping) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        partial = self.model_path.with_suffix(".json.partial")
        partial.write_text(json.dumps(model, indent=1))
        partial.replace(self.model_path)

    def read_model(self) -> dict:
        return json.loads(self.model_path.read_text())


# ---------------------------------------------------------------------------
# Result and the whole run
# ---------------------------------------------------------------------------
@dataclass
class PixelClusterResult:
    params: PixelClusterParams
    fovs: List[str]
    channel_norm: np.ndarray
    pixel_threshold: float
    post_norm: np.ndarray
    nodes: np.ndarray
    node_sums: np.ndarray
    node_counts: np.ndarray
    lut: np.ndarray
    cap: float = 3.0
    class_names: Dict[int, str] = field(default_factory=dict)
    store: Optional[ResultStore] = None
    #: Node images, kept here only when no store is used.
    node_images: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return int(self.lut.max()) if self.lut.size else 0

    def node_image(self, fov: str) -> np.ndarray:
        if fov in self.node_images:
            return self.node_images[fov]
        if self.store is None:
            raise KeyError(fov)
        return self.store.read_nodes(fov)

    def class_image(self, fov: str) -> np.ndarray:
        return self.lut.astype(np.uint16)[self.node_image(fov)]

    def profiles(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(means, counts)`` of the classes; see :func:`class_profiles`."""
        return class_profiles(self.node_sums, self.node_counts, self.lut)

    def regroup(self, n_classes: int, cap: Optional[float] = None) -> np.ndarray:
        """Group the nodes into *n_classes* again; class names are reset."""
        if cap is not None:
            self.cap = float(cap)
        self.lut = metacluster(self.node_sums, self.node_counts, n_classes, self.cap)
        self.class_names = {}
        self.save()
        return self.lut

    def set_lut(self, lut: Sequence[int], class_names: Optional[Mapping[int, str]] = None) -> None:
        """Set the node -> class lookup directly, e.g. after moving a node by hand."""
        lut = np.asarray(lut, dtype=np.uint16)
        if lut.shape != self.lut.shape:
            raise ValueError(f"lookup must have {self.lut.shape[0]} entries")
        lut[0] = 0
        self.lut = lut
        if class_names is not None:
            self.class_names = {int(k): str(v) for k, v in class_names.items()}
        self.save()

    def set_class_names(self, names: Mapping[int, str]) -> None:
        self.class_names = {int(k): str(v) for k, v in names.items() if str(v).strip()}
        self.save(classes=False)

    def to_model(self) -> dict:
        from . import __version__

        return {
            "format_version": FORMAT_VERSION,
            "ueler_version": __version__,
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "method": "pixie-equivalent preprocessing; pyFlowSOM SOM; average-linkage metaclustering",
            "params": {**asdict(self.params), "channels": list(self.params.channels)},
            "cap": self.cap,
            "fovs": list(self.fovs),
            "channel_norm": self.channel_norm.tolist(),
            "pixel_threshold": self.pixel_threshold,
            "post_norm": self.post_norm.tolist(),
            "nodes": self.nodes.tolist(),
            "node_counts": self.node_counts.tolist(),
            "node_sums": self.node_sums.tolist(),
            "lut": self.lut.astype(int).tolist(),
            "class_names": {str(k): v for k, v in sorted(self.class_names.items())},
        }

    def save(self, classes: bool = True) -> None:
        """Write the model and, unless *classes* is false, the class images."""
        if self.store is None:
            return
        if classes:
            self.store.write_classes(self.fovs, self.lut)
        self.store.write_model(self.to_model())

    @classmethod
    def load(cls, root, name: str) -> "PixelClusterResult":
        store = ResultStore(root, name)
        model = store.read_model()
        params = dict(model["params"])
        params["channels"] = tuple(params["channels"])
        return cls(
            params=PixelClusterParams(**params),
            fovs=list(model["fovs"]),
            channel_norm=np.asarray(model["channel_norm"], dtype=np.float64),
            pixel_threshold=float(model["pixel_threshold"]),
            post_norm=np.asarray(model["post_norm"], dtype=np.float64),
            nodes=np.asarray(model["nodes"], dtype=np.float64),
            node_sums=np.asarray(model["node_sums"], dtype=np.float64),
            node_counts=np.asarray(model["node_counts"], dtype=np.int64),
            lut=np.asarray(model["lut"], dtype=np.uint16),
            cap=float(model.get("cap", 3.0)),
            class_names={int(k): v for k, v in model.get("class_names", {}).items()},
            store=store,
        )


def cluster_pixels(
    fovs: Sequence[str],
    opener: Opener,
    params: PixelClusterParams,
    *,
    n_classes: int = 20,
    cap: float = 3.0,
    out_dir=None,
    name: str = "pixel_clusters",
    overwrite: bool = False,
    progress: Optional[Progress] = None,
) -> PixelClusterResult:
    """Run the whole method on *fovs*; see the module docstring.

    With *out_dir*, node and class images and the model are written there and
    the node images are not kept in memory. A result *name* already used in
    *out_dir* is refused unless *overwrite* is true.
    """
    fovs = list(dict.fromkeys(str(f) for f in fovs))
    if not fovs:
        raise ValueError("choose at least one FOV")
    _require_pyflowsom()
    store = None
    node_images: Dict[str, np.ndarray] = {}
    if out_dir is not None:
        store = ResultStore(out_dir, name)
        if store.exists() or store.folder.exists():
            if not overwrite:
                raise FileExistsError(
                    f"a pixel clustering result named '{name}' already exists in {out_dir}; "
                    "choose another name or pass overwrite=True"
                )
            store.clear()
        sink = store.write_nodes
    else:
        sink = node_images.__setitem__

    started = time.perf_counter()
    stats = compute_statistics(fovs, opener, params, progress)
    sample, post_norm = draw_sample(fovs, opener, params, stats, progress)
    nodes = train_som(sample, post_norm, params)
    sums, counts = assign_pixels(fovs, opener, params, stats, post_norm, nodes, sink, progress)
    result = PixelClusterResult(
        params=params,
        fovs=fovs,
        channel_norm=stats.channel_norm,
        pixel_threshold=stats.pixel_threshold,
        post_norm=post_norm,
        nodes=nodes,
        node_sums=sums,
        node_counts=counts,
        lut=metacluster(sums, counts, n_classes, cap),
        cap=float(cap),
        store=store,
        node_images=node_images,
    )
    result.save()
    logger.info(
        "[pixel clustering] %d FOV(s), %d training pixels, %d classes in %.1f s.",
        len(fovs), sample.shape[0], result.n_classes, time.perf_counter() - started,
    )
    return result


# ---------------------------------------------------------------------------
# Viewer helpers
# ---------------------------------------------------------------------------
def viewer_opener(viewer, channels: Sequence[str]) -> Opener:
    """An :data:`Opener` reading full-resolution channels through the viewer's data source."""
    from .fov_reader import open_channels

    wanted = [str(c) for c in channels]

    def opener(fov: str):
        names, arrays, close = open_channels(viewer, fov, wanted)
        by_name = dict(zip(names, arrays))
        missing = [c for c in wanted if c not in by_name]
        if missing:
            close()
            raise KeyError(f"FOV '{fov}' has no channel(s) {', '.join(missing)}")
        return [by_name[c] for c in wanted], close

    return opener


def pixel_annotation_dir(viewer) -> Path:
    """``<dataset settings>/pixel_annotations``: where the viewer's results are written."""
    from .viewer.checkpoint_store import dataset_storage_dir

    base = getattr(viewer, "base_folder", None)
    if not base:
        raise ValueError("the viewer has no dataset folder to store results under")
    return dataset_storage_dir(base, getattr(viewer, "settings_root", None)) / STORAGE_DIR


def cluster_viewer_pixels(
    viewer,
    channels: Sequence[str],
    fovs: Optional[Sequence[str]] = None,
    *,
    name: str = "pixel_clusters",
    n_classes: int = 20,
    cap: float = 3.0,
    overwrite: bool = False,
    progress: Optional[Progress] = None,
    **params,
) -> PixelClusterResult:
    """Cluster the pixels of *fovs* (default: the FOV on screen) of a viewer.

    Extra keyword arguments are :class:`PixelClusterParams` fields. Results go to
    :func:`pixel_annotation_dir`.
    """
    if fovs is None:
        current = getattr(getattr(getattr(viewer, "ui_component", None), "image_selector", None), "value", None)
        if not current:
            raise ValueError("no FOV is shown; pass fovs=[...]")
        fovs = [current]
    settings = PixelClusterParams(channels=tuple(channels), **params)
    return cluster_pixels(
        fovs,
        viewer_opener(viewer, settings.channels),
        settings,
        n_classes=n_classes,
        cap=cap,
        out_dir=pixel_annotation_dir(viewer),
        name=name,
        overwrite=overwrite,
        progress=progress,
    )
