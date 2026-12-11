"""Read a FOV's channels at full resolution, independently of the viewer's caches.

Shared by the SpatialData export and pixel clustering: both need every pixel of
a FOV, whatever the data source (channel folders, OME-TIFF, BioImage Archive,
SpatialData), without disturbing what the viewer shows, its downsample factor
or its memory.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["data_source", "frame_index", "open_channels", "open_masks"]


def data_source(viewer):
    """The viewer's remote or store-backed data source, or ``None``."""
    return getattr(viewer, "_data_source", None) or getattr(viewer, "data_source", None)


def frame_index(viewer, fov: str) -> int:
    """The z / time frame the viewer shows for *fov*."""
    by_fov = getattr(viewer, "frame_index_by_fov", {}) or {}
    return int(by_fov.get(fov, getattr(viewer, "current_frame_index", 0) or 0))


def open_channels(
    viewer, fov: str, channels: Optional[Sequence[str]]
) -> Tuple[List[str], list, Callable[[], None]]:
    """``(names, arrays, close)`` of *fov* at full resolution, read lazily.

    *channels* restricts and is matched by name; ``None`` means every channel.
    The arrays are 2-D array-likes (NumPy or Dask) in the FOV's channel order.
    A fresh reader is used rather than the viewer's caches, so the viewer's
    state, downsample factor and memory stay as they are. Call ``close()``
    when done.
    """
    from .data_loader import (
        OMEFovWrapper,
        load_channel_struct_fov,
        load_one_channel_fov,
    )

    mode = getattr(viewer, "_fov_mode", "folder")
    source = data_source(viewer)
    wrapper = None
    names: List[str]
    if mode == "ome-tiff":
        path = viewer._ome_tiff_path(fov)
        if path is None:
            raise FileNotFoundError(f"no OME-TIFF file for FOV '{fov}'")
        wrapper = OMEFovWrapper(path, ds_factor=1)
    elif mode == "bia" and source is not None:
        opened = source.open_fov(fov, 1)
        if isinstance(opened, OMEFovWrapper):
            wrapper = opened
        else:
            names = list(opened.keys())
    else:
        struct = load_channel_struct_fov(fov, viewer.base_folder)
        if struct is None:
            raise FileNotFoundError(f"no channel images for FOV '{fov}'")
        names = list(struct.keys())

    if wrapper is not None:
        wrapper.set_downsample_factor(1)
        wrapper.set_frame_index(frame_index(viewer, fov))
        names = list(wrapper.get_channel_names())

    wanted = [n for n in names if channels is None or n in set(channels)]
    arrays = []
    for channel in wanted:
        if wrapper is not None:
            array = wrapper[channel]
        elif mode == "bia":
            array = source.load_channel(fov, channel, {}, compute_stats=False)
        else:
            array = load_one_channel_fov(fov, viewer.base_folder, {}, (channel,), compute_stats=False)
        arrays.append(array)
    close = getattr(wrapper, "close", None) or (lambda: None)
    return wanted, arrays, close


def open_masks(viewer, fov: str, names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """``{mask name: label image}`` of *fov* at full resolution, as stored.

    Read from the masks folder (or the data source's, prefetched first for a
    BioImage Archive study), not from the viewer's mask cache: the cache may hold
    labels hidden for display. *names* restricts the result; ``None`` means every
    mask. Empty when the dataset has no masks.
    """
    from .data_loader import load_masks_for_fov

    if not getattr(viewer, "masks_available", False) or not getattr(viewer, "masks_folder", None):
        return {}
    source = data_source(viewer)
    if getattr(viewer, "_fov_mode", None) == "bia" and source is not None and hasattr(source, "prefetch_masks"):
        source.prefetch_masks(fov)
    masks = load_masks_for_fov(fov, viewer.masks_folder, set())
    if names is not None:
        wanted = set(str(n) for n in names)
        masks = {k: v for k, v in masks.items() if k in wanted}
    return masks
