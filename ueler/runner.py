"""Notebook-friendly entry points for launching the UELer viewer."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Sequence, TYPE_CHECKING, Union

_logger = logging.getLogger(__name__)

__all__ = [
	"run_viewer",
	"run_viewer_bia",
	"run_viewer_spatialdata",
	"load_cell_table",
	"load_bia_cell_table",
]

PathLike = Union[str, Path]

if TYPE_CHECKING:
	from .viewer.main_viewer import ImageMaskViewer
else:  # pragma: no cover - runtime placeholder to avoid heavy imports
	ImageMaskViewer = Any  # type: ignore[assignment]



class _ViewerFactory(Protocol):  # pragma: no cover - structural typing helper
	def __call__(
		self,
		base_folder: str,
		*,
		masks_folder: Optional[str] = ...,
		annotations_folder: Optional[str] = ...,
		settings_path: Optional[str] = ...,
		**kwargs,
	) -> "ImageMaskViewer":
		...


def _normalise_directory(path: PathLike, *, argument: str) -> str:
	"""Expand and validate a required directory argument."""

	directory = Path(path).expanduser()
	if not directory.exists():
		raise FileNotFoundError(f"{argument} '{directory}' does not exist")
	if not directory.is_dir():
		raise NotADirectoryError(f"{argument} '{directory}' is not a directory")
	return str(directory)


def _normalise_optional_directory(path: Optional[PathLike], *, argument: str) -> Optional[str]:
	"""Expand optional directory arguments if they are provided."""

	if path is None:
		return None
	directory = Path(path).expanduser()
	if not directory.exists():
		raise FileNotFoundError(f"{argument} '{directory}' does not exist")
	if not directory.is_dir():
		raise NotADirectoryError(f"{argument} '{directory}' is not a directory")
	return str(directory)


def _normalise_settings_path(path: Optional[PathLike], *, argument: str) -> Optional[str]:
	"""Expand an optional settings-root override without requiring it to exist yet.

	Unlike ``_normalise_optional_directory``, the target subfolder (and
	``settings_path`` itself) is created on demand by the viewer, so this only
	rejects the path when it already exists as something other than a directory.
	"""

	if path is None:
		return None
	directory = Path(path).expanduser()
	if directory.exists() and not directory.is_dir():
		raise NotADirectoryError(f"{argument} '{directory}' is not a directory")
	return str(directory)


def _normalise_file(path: PathLike, *, argument: str) -> str:
	"""Validate that *path* points to an existing file and normalise it."""

	file_path = Path(path).expanduser()
	if not file_path.exists():
		raise FileNotFoundError(f"{argument} '{file_path}' does not exist")
	if not file_path.is_file():
		raise FileNotFoundError(f"{argument} '{file_path}' is not a file")
	return str(file_path)


def _load_viewer_factory() -> _ViewerFactory:
	from .viewer.main_viewer import ImageMaskViewer as _ImageMaskViewer

	return _ImageMaskViewer


def _load_display_helpers() -> tuple[Callable[["ImageMaskViewer"], None], Callable[["ImageMaskViewer"], None]]:
	from .viewer.ui_components import display_ui as _display_ui, update_wide_plugin_panel as _update_panel

	return _display_ui, _update_panel


def _drop_removed_kwargs(viewer_kwargs: dict, *, caller: str) -> None:
	"""Discard keyword arguments that UELer no longer accepts.

	``**viewer_kwargs`` is forwarded verbatim to the viewer factory, so a caller
	still passing a removed argument would otherwise hit an opaque ``TypeError``
	from ``ImageMaskViewer`` instead of learning that the argument is gone.
	"""

	if "ensure_aliases" in viewer_kwargs:
		viewer_kwargs.pop("ensure_aliases")
		warnings.warn(
			f"{caller}(ensure_aliases=...) is ignored: the pre-0.2 import "
			"compatibility shims have been removed. Import from the 'ueler.*' "
			"namespace instead.",
			DeprecationWarning,
			stacklevel=3,
		)


def run_viewer(
	base_folder: PathLike,
	*,
	masks_folder: Optional[PathLike] = None,
	annotations_folder: Optional[PathLike] = None,
	settings_path: Optional[PathLike] = None,
	auto_display: bool = True,
	after_plugins: bool = True,
	viewer_factory: Optional[_ViewerFactory] = None,
	display_callback: Optional[Callable[["ImageMaskViewer"], None]] = None,
	**viewer_kwargs,
) -> "ImageMaskViewer":
	"""Initialise the viewer with sensible defaults for notebook use.

	Parameters
	----------
	base_folder:
		Root directory containing the dataset (must exist).
	masks_folder, annotations_folder:
		Optional directories providing masks and annotation rasters. When omitted,
		the viewer's default discovery rules apply.
	settings_path:
		Optional directory to store the ``.UELer`` settings/cache folder outside
		``base_folder`` (issue #137) — useful when ``base_folder`` is read-only or
		must stay untouched for a downstream pipeline. When given, settings are
		written to ``<settings_path>/<base_folder name>/.UELer`` instead of
		``<base_folder>/.UELer``. Defaults to ``None``, keeping the settings
		folder inside ``base_folder`` as before.
	auto_display:
		If ``True`` (default) render the widget tree immediately via
		``display_ui``.
	after_plugins:
		Call ``viewer.after_all_plugins_loaded()`` after displaying the UI when
		available (defaults to ``True``).
	viewer_factory:
		Optional factory to construct the viewer instance. Defaults to
		:class:`~ueler.viewer.main_viewer.ImageMaskViewer` and is primarily
		intended for testing.
	display_callback:
		Override the display helper (defaults to
		:func:`~ueler.viewer.ui_components.display_ui`).
	**viewer_kwargs:
		Additional keyword arguments forwarded to the viewer factory.

	Returns
	-------
	ueler.viewer.main_viewer.ImageMaskViewer
		The constructed viewer instance for continued interaction within the
		notebook session.
	"""

	_drop_removed_kwargs(viewer_kwargs, caller="run_viewer")

	base_dir = _normalise_directory(base_folder, argument="base_folder")
	masks_dir = _normalise_optional_directory(masks_folder, argument="masks_folder")
	annotations_dir = _normalise_optional_directory(
		annotations_folder, argument="annotations_folder"
	)
	settings_dir = _normalise_settings_path(settings_path, argument="settings_path")

	if viewer_factory is None:
		factory: _ViewerFactory = _load_viewer_factory()
	else:
		factory = viewer_factory

	viewer: "ImageMaskViewer" = factory(
		base_dir,
		masks_folder=masks_dir,
		annotations_folder=annotations_dir,
		settings_path=settings_dir,
		**viewer_kwargs,
	)

	_finalise_viewer(
		viewer,
		auto_display=auto_display,
		after_plugins=after_plugins,
		display_callback=display_callback,
	)
	return viewer


def _finalise_viewer(
	viewer: "ImageMaskViewer",
	*,
	auto_display: bool,
	after_plugins: bool,
	display_callback: Optional[Callable[["ImageMaskViewer"], None]],
) -> None:
	"""Shared display + post-plugin tail for the viewer entry points."""

	if auto_display:
		default_display, update_panel = _load_display_helpers()
		display_fn = display_callback or default_display
		display_fn(viewer)
		update_panel(viewer)

	if after_plugins:
		post_loader = getattr(viewer, "after_all_plugins_loaded", None)
		if callable(post_loader):
			post_loader()


def _bia_workspace(source: str, local_dir: Optional[PathLike]) -> Path:
	"""Resolve (and create) the local workspace root for a BIA study.

	Holds persistent ``.UELer`` state plus a ``cache/`` subtree of downloaded
	images. Defaults to ``~/.ueler/bia/<accession-or-slug>/``.
	"""

	if local_dir is not None:
		root = Path(local_dir).expanduser()
	else:
		token = source.strip()
		if "://" in token:
			slug = token.rstrip("/").split("/")[-1] or "study"
		else:
			slug = token.upper()
		slug = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in slug) or "study"
		root = Path.home() / ".ueler" / "bia" / slug
	(root / "cache").mkdir(parents=True, exist_ok=True)
	return root


def run_viewer_bia(
	source: str,
	*,
	descriptor: Optional[object] = None,
	local_dir: Optional[PathLike] = None,
	max_download_bytes: Optional[int] = None,
	cell_table: bool = False,
	cell_table_fovs: Optional[Sequence[str]] = None,
	auto_display: bool = True,
	after_plugins: bool = True,
	viewer_factory: Optional[_ViewerFactory] = None,
	display_callback: Optional[Callable[["ImageMaskViewer"], None]] = None,
	data_source_factory: Optional[Callable[..., object]] = None,
	**viewer_kwargs,
) -> "ImageMaskViewer":
	"""Stream-load a BioImage Archive study into the viewer (issue #110).

	Parameters
	----------
	source:
		A BIA accession id (e.g. ``"S-BIAD2557"``) or a direct HTTPS base URL to
		the study's file tree.
	descriptor:
		Optional layout descriptor (a ``dict`` or a path to a JSON file) mapping
		the study's files onto FOVs / channels / masks. When omitted, a
		best-effort auto-detection of the folder-per-FOV / OME-TIFF-per-FOV
		layouts is attempted.
	local_dir:
		Override the local workspace root (defaults to
		``~/.ueler/bia/<accession>/``). Persistent ``.UELer`` state lives under
		``<workspace>/.UELer`` and downloaded image/mask files under
		``<workspace>/cache``.
	max_download_bytes:
		Ceiling for caching a single non-pyramidal OME-TIFF FOV (default 2 GiB).
		Opening a larger non-pyramidal remote OME raises rather than silently
		downloading the whole file; raise this only if you truly intend to.
	cell_table:
		Attach the study's cell table when the descriptor declares one via its
		``cell_table`` key (issue #140).  Defaults to ``False``, since a study
		cell table can be hundreds of MB and fetching it is a visible wait; use
		:func:`load_bia_cell_table` to attach it after the viewer is open.
	cell_table_fovs:
		Restrict the fetched cell table to these FOVs (CSV tables only).  The rows
		are filtered while streaming, so a large table never has to be held whole.
		Ignored unless ``cell_table`` is ``True``.
	data_source_factory:
		Optional factory returning the data-source object; primarily for testing.
		Defaults to :class:`ueler.bia_loader.BIADataSource`.

	Returns
	-------
	ueler.viewer.main_viewer.ImageMaskViewer
	"""

	_drop_removed_kwargs(viewer_kwargs, caller="run_viewer_bia")

	descriptor_obj = _load_descriptor(descriptor)
	workspace = _bia_workspace(source, local_dir)

	if data_source_factory is None:
		from .bia_loader import BIADataSource as _BIADataSource

		data_source_factory = _BIADataSource

	from .bia_loader import bia_network_errors

	with bia_network_errors(f"opening the study {source!r}"):
		data_source = data_source_factory(
			source,
			cache_dir=str(workspace / "cache"),
			descriptor=descriptor_obj,
			max_download_bytes=max_download_bytes,
		)

	factory: _ViewerFactory = viewer_factory or _load_viewer_factory()
	# The viewer loads the first FOV while it is built, so a dropped connection
	# surfaces here (often as a truncated zip, ``BadZipFile``, with the network
	# error as its context); ``bia_network_errors`` finds it in the chain.
	with bia_network_errors("loading its first field of view"):
		viewer: "ImageMaskViewer" = factory(
			str(workspace),
			data_source=data_source,
			**viewer_kwargs,
		)

	if cell_table:
		# Attach before the display / after_all_plugins_loaded tail so the plugins
		# are built once, against a viewer that already has cell data.
		with bia_network_errors("loading its cell table"):
			_attach_bia_cell_table(viewer, data_source, fovs=cell_table_fovs, force=False)

	_finalise_viewer(
		viewer,
		auto_display=auto_display,
		after_plugins=after_plugins,
		display_callback=display_callback,
	)
	return viewer


def _spatialdata_workspace(source: Any, local_dir: Optional[PathLike]) -> Path:
	"""Resolve (and create) the local workspace for a SpatialData / OME-Zarr source.

	Holds persistent ``.UELer`` state plus a ``cache/`` subtree (extracted masks,
	downloaded archives). Defaults to ``~/.ueler/spatialdata/<name>-<hash>/``,
	where the hash of the full path or URL keeps two stores with the same file
	name apart.
	"""

	if local_dir is not None:
		root = Path(local_dir).expanduser()
	else:
		import hashlib

		if isinstance(source, (str, Path)):
			token = str(source)
			if "://" not in token:
				token = str(Path(token).expanduser().resolve())
		else:
			token = str(getattr(source, "path", None) or "in_memory")
		name = token.rstrip("/").split("/")[-1] or "store"
		for suffix in (".zip", ".zarr", ".ome"):
			if name.lower().endswith(suffix):
				name = name[: -len(suffix)]
		name = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name) or "store"
		digest = hashlib.sha1(token.encode("utf-8")).hexdigest()[:8]
		root = Path.home() / ".ueler" / "spatialdata" / f"{name}-{digest}"
	(root / "cache").mkdir(parents=True, exist_ok=True)
	return root


def _apply_data_mapping(viewer: "ImageMaskViewer", keys: dict) -> None:
	"""Point the Data-mapping fields at the columns a SpatialData table uses."""

	ui = getattr(viewer, "ui_component", None)
	for attribute, value in keys.items():
		if not value:
			continue
		widget = getattr(ui, attribute, None)
		if widget is not None:
			try:
				widget.value = value
			except Exception:
				_logger.debug("[runner] could not set %s to %r", attribute, value, exc_info=True)
		setattr(viewer, attribute, value)
	refresh = getattr(viewer, "refresh_data_mapping_options", None)
	if callable(refresh):
		refresh()
	check_untabled = getattr(viewer, "check_untabled_labels", None)
	if callable(check_untabled):
		check_untabled()


def run_viewer_spatialdata(
	source: Any,
	*,
	table: Optional[str] = None,
	image_elements: Optional[Sequence[str]] = None,
	cell_table: bool = True,
	layer: Optional[str] = None,
	obsm_keys: Optional[Sequence[str]] = None,
	local_dir: Optional[PathLike] = None,
	auto_display: bool = True,
	after_plugins: bool = True,
	viewer_factory: Optional[_ViewerFactory] = None,
	display_callback: Optional[Callable[["ImageMaskViewer"], None]] = None,
	**viewer_kwargs,
) -> "ImageMaskViewer":
	"""Open a SpatialData object or store, or a plain OME-Zarr image, in the viewer.

	Needs the ``spatialdata`` extra (Python 3.12 or newer):
	``pip install "ueler-viewer[spatialdata]"``.

	Parameters
	----------
	source:
		One of: an in-memory :class:`spatialdata.SpatialData` object; a local
		path or URL of a SpatialData ``.zarr`` store; a ``.zip`` of one (local or
		URL; downloaded and extracted into the workspace once); or a local path
		of a plain OME-Zarr (OME-NGFF) image, which opens as one FOV with no masks
		or table.
	table:
		The table element to use as the cell table. Default: the table that
		annotates the FOVs' label elements.
	image_elements:
		Restrict the FOVs to these image elements. Default: every image element.
	cell_table:
		Attach the table (default ``True``). Its ``region_key`` becomes a ``fov``
		column (``ueler_fov`` if the table has a ``fov`` column already), its
		``instance_key`` the label key, and ``obsm['spatial']`` the X/Y keys.
	layer, obsm_keys:
		As for :func:`load_cell_table`: read ``adata.layers[layer]`` instead of
		``X``; expose these ``obsm`` entries even when wide.
	local_dir:
		Override the local workspace (default ``~/.ueler/spatialdata/<name>-<hash>/``),
		which holds the ``.UELer`` settings and the extracted mask files.

	Every image element becomes one FOV; every label element that lines up with
	an image (same pixel grid, or a pure scale of it) becomes a mask layer of
	that FOV, named after the element without the ``<fov>_`` prefix. Elements
	that would need a translation, rotation or affine to line up are skipped and
	listed on ``viewer.data_source.skipped``.
	"""

	from .spatialdata_backend import (
		OMEZarrDataSource,
		SpatialDataSource,
		is_ome_zarr,
		is_spatialdata,
		open_spatialdata,
		resolve_zip,
	)

	_drop_removed_kwargs(viewer_kwargs, caller="run_viewer_spatialdata")
	workspace = _spatialdata_workspace(source, local_dir)
	cache_dir = workspace / "cache"

	if not is_spatialdata(source):
		token = str(source)
		if token.lower().rstrip("/").endswith(".zip"):
			source = resolve_zip(token, cache_dir)
		elif "://" not in token:
			path = Path(token).expanduser()
			if not path.exists():
				raise FileNotFoundError(f"'{path}' does not exist")
			source = str(path)

	data_source: object
	if not is_spatialdata(source) and "://" not in str(source) and is_ome_zarr(source):
		data_source = OMEZarrDataSource(source, cache_dir=cache_dir)
	else:
		data_source = SpatialDataSource(
			open_spatialdata(source),
			cache_dir=cache_dir,
			image_elements=image_elements,
			table=table,
		)
		if not data_source.list_fovs():
			skipped = getattr(data_source, "skipped", {})
			detail = "; ".join(f"{k}: {v}" for k, v in skipped.items())
			raise ValueError(
				"The SpatialData object has no image element UELer can show"
				+ (f" ({detail})." if detail else ".")
			)

	factory: _ViewerFactory = viewer_factory or _load_viewer_factory()
	viewer: "ImageMaskViewer" = factory(
		str(workspace),
		data_source=data_source,
		**viewer_kwargs,
	)

	if cell_table and isinstance(data_source, SpatialDataSource):
		adata, keys = data_source.cell_table()
		if adata is None:
			_logger.info("[runner] the SpatialData object has no table for these FOVs; opened images only.")
		else:
			anndata_kwargs = {}
			if layer is not None:
				anndata_kwargs["layer"] = layer
			if obsm_keys is not None:
				anndata_kwargs["obsm_keys"] = obsm_keys
			viewer.set_cell_table(adata, **anndata_kwargs)
			_apply_data_mapping(viewer, keys)

	_finalise_viewer(
		viewer,
		auto_display=auto_display,
		after_plugins=after_plugins,
		display_callback=display_callback,
	)
	return viewer


def _bia_data_source(viewer: "ImageMaskViewer") -> object:
	"""Return the BIA data source backing *viewer*, with an actionable error."""

	source = getattr(viewer, "data_source", None) or getattr(viewer, "_data_source", None)
	if source is None:
		raise ValueError(
			"This viewer is not backed by a BioImage Archive study. Open it with "
			"run_viewer_bia(...) first, or load a local file with "
			"load_cell_table(viewer, cell_table_path=...)."
		)
	return source


def _fetch_bia_cell_table(
	data_source: object,
	*,
	fovs: Optional[Sequence[str]],
	force: bool,
) -> str:
	"""Cache the study's cell table locally and return the file path."""

	if not getattr(data_source, "has_cell_table", False):
		raise ValueError(
			"The study descriptor declares no cell table. Add a 'cell_table' key to the "
			"descriptor, e.g. cell_table='Files/.../cell_table.csv' (or "
			"{'path': ..., 'fov_column': ...}), and reopen the viewer."
		)
	path = data_source.fetch_cell_table(fovs, force=force)
	if path is None:  # pragma: no cover - guarded by has_cell_table above
		raise ValueError("The study's cell table could not be fetched.")
	_logger.info("[runner] BIA cell table cached at %s", path)
	return str(path)


def _attach_bia_cell_table(
	viewer: "ImageMaskViewer",
	data_source: object,
	*,
	fovs: Optional[Sequence[str]],
	force: bool,
) -> None:
	"""Attach the study's cell table to *viewer*, streaming it when it is Parquet.

	A Parquet table (#141) is never downloaded: the file is opened over HTTP range
	requests and only the spine is read, so the viewer comes up against the whole
	table -- every row, every column name -- having fetched a few MB.  Every other
	format goes through :meth:`BIADataSource.fetch_cell_table`, which caches a
	local copy and, for a CSV, can filter it down to *fovs* on the way.
	"""

	if not getattr(data_source, "has_cell_table", False):
		raise ValueError(
			"The study descriptor declares no cell table. Add a 'cell_table' key to the "
			"descriptor, e.g. cell_table='Files/.../cell_table.csv' (or "
			"{'path': ..., 'fov_column': ...}), and reopen the viewer."
		)

	if getattr(data_source, "cell_table_is_parquet", False):
		if fovs is not None:
			_logger.info(
				"[runner] the study's cell table is Parquet, so it is read column by "
				"column over the network and the fovs filter is unnecessary; every row "
				"is available."
			)
		source = data_source.open_cell_table_source()
		attach = getattr(viewer, "set_parquet_cell_table", None)
		if not callable(attach):
			raise AttributeError("viewer does not support a Parquet cell table")
		attach(source)
		return

	viewer.load_cell_table_from_path(
		_fetch_bia_cell_table(data_source, fovs=fovs, force=force)
	)


def _load_descriptor(descriptor: Optional[object]) -> Optional[dict]:
	"""Accept a descriptor as a dict or a path to a JSON file."""

	if descriptor is None or isinstance(descriptor, dict):
		return descriptor
	path = Path(str(descriptor)).expanduser()
	if not path.is_file():
		raise FileNotFoundError(f"descriptor '{path}' does not exist")
	import json

	with open(path, "r", encoding="utf-8") as fh:
		return json.load(fh)


def _refresh_viewer_state(viewer: "ImageMaskViewer") -> None:
	"""Refresh viewer controls after mutating underlying data."""
	_logger.debug("[runner] _refresh_viewer_state: update_marker_set_dropdown")
	viewer.update_marker_set_dropdown()

	_logger.debug("[runner] _refresh_viewer_state: update_controls")
	viewer.update_controls(None)

	_logger.debug("[runner] _refresh_viewer_state: on_image_change")
	try:
		viewer.on_image_change(None)
	except AttributeError:
		_logger.debug("[runner] Skipping on_image_change refresh; side plots not fully initialised.")

	_logger.debug("[runner] _refresh_viewer_state: on_image_change done")

	# In map mode, run the same activation path used by map-selector changes.
	# load_cell_table -> on_image_change mutates FOV-derived state even when the
	# stitched map is the active viewport; re-activating the current map keeps
	# map canvas and viewport state in sync before the next render.
	map_mode_active = getattr(viewer, "_map_mode_active", False)
	if isinstance(map_mode_active, bool) and map_mode_active:
		active_map_id = getattr(viewer, "_active_map_id", None)
		if not active_map_id:
			ui = getattr(viewer, "ui_component", None)
			selector = getattr(ui, "map_selector", None)
			active_map_id = getattr(selector, "value", None)
		activate = getattr(viewer, "_activate_map_mode", None)
		if active_map_id is not None and callable(activate):
			_logger.debug("[runner] _refresh_viewer_state: _activate_map_mode(%r)", active_map_id)
			try:
				activate(str(active_map_id))
			except Exception:
				_logger.debug("[runner] Failed to re-activate map mode during refresh.")
		refresh_map_controls = getattr(viewer, "_refresh_map_controls", None)
		if callable(refresh_map_controls):
			_logger.debug("[runner] _refresh_viewer_state: _refresh_map_controls")
			refresh_map_controls()
	_logger.debug("[runner] _refresh_viewer_state: update_display")
	viewer.update_display(viewer.current_downsample_factor)
	_logger.debug("[runner] _refresh_viewer_state: update_keys")
	viewer.update_keys(None)
	_logger.debug("[runner] _refresh_viewer_state: refresh_bottom_panel")
	viewer.refresh_bottom_panel()
	_logger.debug("[runner] _refresh_viewer_state: inform_plugins")
	viewer.inform_plugins('refresh_roi_table')
	_logger.debug("[runner] _refresh_viewer_state: DONE")


def load_cell_table(
	viewer: "ImageMaskViewer",
	*,
	cell_table_path: Optional[PathLike] = None,
	cell_table: Any = None,
	layer: Optional[str] = None,
	obsm_keys: Optional[Sequence[str]] = None,
	auto_display: bool = True,
	after_plugins: bool = True,
) -> "ImageMaskViewer":
	"""Attach a cell table to an existing viewer and re-render the UI.

	Exactly one of ``cell_table_path`` or ``cell_table`` must be provided. The
	former loads a ``.csv``, ``.parquet`` or ``.h5ad`` file on demand -- a Parquet
	file is opened column-lazily, so only the spine is read up front and every
	other column arrives on first use (#141); the latter is forwarded to
	:meth:`ImageMaskViewer.set_cell_table` and accepts either a pandas
	``DataFrame`` or an :class:`anndata.AnnData`.

	For AnnData input the object itself is kept on the viewer and a DataFrame view
	of it is derived — ``obs`` columns, one column per ``var_names`` entry, and any
	narrow ``obsm`` array (#123). ``layer`` reads an entry of ``adata.layers``
	instead of ``X``; ``obsm_keys`` names ``obsm`` entries to expose even when they
	are too wide to be included by default. Both are ignored for CSV input and
	rejected for a plain ``DataFrame``.
	"""

	if viewer is None:
		raise ValueError("viewer must be provided")
	if (cell_table_path is None) == (cell_table is None):
		raise ValueError("Provide exactly one of cell_table_path or cell_table")

	anndata_kwargs = {}
	if layer is not None:
		anndata_kwargs["layer"] = layer
	if obsm_keys is not None:
		anndata_kwargs["obsm_keys"] = obsm_keys

	if cell_table_path is not None:
		file_path = _normalise_file(cell_table_path, argument="cell_table_path")
		load = getattr(viewer, "load_cell_table_from_path", None)
		if not callable(load):
			raise AttributeError("viewer does not support loading a cell table from path")
		load(file_path, **anndata_kwargs)
	else:
		setter = getattr(viewer, "set_cell_table", None)
		if not callable(setter):
			raise AttributeError("viewer does not support setting a cell table directly")
		setter(cell_table, **anndata_kwargs)

	_refresh_viewer_state(viewer)

	if auto_display:
		display_fn, update_panel = _load_display_helpers()
		display_fn(viewer)
		update_panel(viewer)

	if after_plugins:
		post_loader = getattr(viewer, "after_all_plugins_loaded", None)
		if callable(post_loader):
			post_loader()

	return viewer


def load_bia_cell_table(
	viewer: "ImageMaskViewer",
	*,
	fovs: Optional[Sequence[str]] = None,
	force: bool = False,
	auto_display: bool = True,
	after_plugins: bool = True,
) -> "ImageMaskViewer":
	"""Attach the cell table of the BIA study *viewer* was opened from (issue #140).

	A **Parquet** table is opened in place and read column by column over HTTP range
	requests (#141): the viewer comes up with every row and every column *name*
	having fetched only the footer and the spine, and ``fovs`` is unnecessary
	because no column costs more than the column itself. Any other format is
	fetched into the workspace cache and loaded from there, with the same refresh
	and redisplay behaviour as for a local file.

	``fovs`` restricts a CSV table to the rows of those FOVs — the filtering happens
	while the file streams, so a large table (``S-BIAD2557``'s is 361 MB / ~440 k
	rows) never has to be downloaded or parsed whole. Passing
	``viewer.available_fovs[:12]`` keeps a memory-constrained session such as Binder
	comfortable; ``None`` fetches the entire table. ``force`` re-fetches a table that
	is already cached.
	"""

	if viewer is None:
		raise ValueError("viewer must be provided")

	from .bia_loader import bia_network_errors

	data_source = _bia_data_source(viewer)
	with bia_network_errors("loading the study's cell table"):
		_attach_bia_cell_table(viewer, data_source, fovs=fovs, force=force)
	_refresh_viewer_state(viewer)

	if auto_display:
		display_fn, update_panel = _load_display_helpers()
		display_fn(viewer)
		update_panel(viewer)

	if after_plugins:
		post_loader = getattr(viewer, "after_all_plugins_loaded", None)
		if callable(post_loader):
			post_loader()

	return viewer
