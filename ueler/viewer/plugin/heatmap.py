# viewer/cell_gallery.py

import logging

from ipywidgets import (SelectMultiple, FloatSlider, Dropdown, VBox, Output, TagsInput,
                        Checkbox, Text, Button, HBox, Layout, IntSlider, Tab, RadioButtons, HTML)
from scipy.cluster.hierarchy import dendrogram
import pandas as pd
from ueler.cell_table import categorical_columns, table_schema
from ueler.viewer.observable import Observable
from ueler.viewer.plugin.plugin_base import PluginBase
from ueler.viewer.plugin.heatmap_adapter import HeatmapModeAdapter
from ueler.viewer.plugin.heatmap_layers import DataLayer, InteractionLayer, DisplayLayer
from ueler.viewer.plugin._heatmap_pixel_source import PixelSourceLayer
from ueler.viewer.plugin import _chart_common

_logger = logging.getLogger(__name__)

class HeatmapDisplay(PixelSourceLayer, DataLayer, InteractionLayer, DisplayLayer, PluginBase):
    def __init__(self, main_viewer, width, height):
        super().__init__(main_viewer, width, height)
        self.SidePlots_id = "heatmap_output"
        self.displayed_name = "Heatmap"
        # Permanently allocated to the wide-footer panel (#121 reply): the heatmap
        # always lives in the footer and always renders in the wide (horizontal)
        # orientation, so it is skipped in the side accordion and the old
        # footer/side + orientation toggle is gone.
        self.footer_only = True
        self.main_viewer = main_viewer
        self.width = width
        self.height = height

        self.adapter = HeatmapModeAdapter(mode="wide")
        # Rows come from the cell table (None) or a pixel clustering result.
        self.pixel_source = None
        self._unsaved = False

        self.ui_component = UiComponent(self)
        self.data = Data()
        self._cutoff_lock_reason = None
        self._lock_override_requested = False
        self._suppress_lock_observer = False
        # Keep Assign tab controls in sync with current cluster selection state.
        self.data.current_clusters["index"].add_observer(self.update_ui_components)
        self.ui_component.lock_cutoff_button.observe(self._on_lock_cutoff_change, names='value')
        self.ui_component.lock_override_button.on_click(self._request_lock_override)
        # Load the channels of the selected marker set into this plugin's picker
        # (local only — does not repaint the main image viewer). Mirrors the
        # scatter/histogram plugins (issue #117).
        self.ui_component.channel_selector_bundle.load_button.on_click(
            lambda _btn: _chart_common.apply_marker_set_to_selector(
                self.ui_component.channel_selector_bundle, self.main_viewer
            )
        )
        self.plot_output = Output()

        self.orientation_state = {
            "horizontal": False,
            "view": None,
            "cluster_axis": 0,
            "marker_axis": 1,
            "cluster_index": None,
            "marker_index": None,
            "cluster_order_positions": [],
            "marker_order_positions": [],
            "cluster_leaves": [],
            "marker_leaves": []
        }

        self.initiate_ui()
        self.refresh_sources()
        self._initialize_meta_cluster_registry()
        self.setup_widget_observers()
        # Prime the Assign tab controls to reflect any restored selection state.
        self.update_ui_components(self.data.current_clusters["index"].value)
        self._reset_selection_cache()
        self.initialized = True

    def _on_lock_cutoff_change(self, change):
        if self._suppress_lock_observer:
            return

        owner = change['owner']
        new_value = change['new']

        if new_value:
            reason = self._cutoff_lock_reason or "Cutoff lock engaged"
            _logger.warning("%s. Use 'Unlock once' before editing the dendrogram.", reason)
            self._lock_override_requested = False
            self.ui_component.lock_override_button.disabled = False
            return

        if self._lock_override_requested:
            _logger.info("Cutoff unlock granted. Adjust the dendrogram, then reapply the lock when done.")
            self._lock_override_requested = False
            self._cutoff_lock_reason = None
            return

        _logger.warning("Cutoff edits require the lock. Use 'Unlock once' to temporarily disable it.")
        self._suppress_lock_observer = True
        owner.value = True
        self._suppress_lock_observer = False

    def _request_lock_override(self, *_):
        if not self.ui_component.lock_cutoff_button.value:
            _logger.info("Cutoff is already unlocked.")
            return

        self._lock_override_requested = True
        self._cutoff_lock_reason = None
        self.ui_component.lock_override_button.disabled = True
        _logger.info("Unlock request accepted. You may adjust the dendrogram until it relocks.")
        self.ui_component.lock_cutoff_button.value = False

class UiComponent:
    def __init__(self, parent):
        # Shared channel picker (issue #117): reuse the same bundle as the scatter
        # and histogram plugins so the marker-selection UI/UX is identical — a
        # TagsInput plus a "Marker set:" dropdown + "Load set" button. Aliasing
        # ``channel_selector`` to ``bundle.tags`` keeps every existing
        # ``ui_component.channel_selector.value`` access working unchanged.
        self.channel_selector_bundle = _chart_common.build_channel_selector(
            parent.main_viewer
        )
        self.channel_selector = self.channel_selector_bundle.tags
        # What the rows are: the cell table, or a pixel clustering result's SOM
        # nodes. Picking only chooses; Open switches, asking first if there are
        # unsaved edits.
        self.source_dropdown = Dropdown(
            options=[],
            description='Source:',
            style={'description_width': 'auto'},
            layout=Layout(width='99%')
        )
        self.source_open_button = Button(
            description='Open',
            icon='folder-open',
            tooltip='Show the chosen source in the heatmap',
        )
        self.source_open_button.on_click(parent.open_selected_source)
        self.source_status = HTML(value='')
        cluster_columns = categorical_columns(table_schema(parent.main_viewer))
        self.high_level_cluster_dropdown = Dropdown(
            options=cluster_columns,
            description='Class:',
            style={'description_width': 'auto'},
            layout=Layout(width='99%')
        )
        self.subset_on_dropdown = Dropdown(
            options=cluster_columns,
            description='Subset on:',
            style={'description_width': 'auto'},
            layout=Layout(width='99%')
        )
        self.subset_on_dropdown.observe(parent.on_subset_on_dropdown_change, names='value')
        self.subset_selector = SelectMultiple(
            options=[],  # This will be updated later
            description='Subset:',
            disabled=False,
            style={'description_width': 'auto'},
            layout=Layout(width='99%')
        )
        # Widgets for interactivity
        self.cluster_method_dropdown = Dropdown(
            options=['single', 'complete', 'average', 'ward'],
            value='average',
            description='Linkage:',
        )
        self.distance_metric_dropdown = Dropdown(
            options=['euclidean', 'cityblock', 'cosine', 'correlation'],
            value='euclidean',
            description='Metric:',
        )
        self.zscore_across_markers_checkbox = Checkbox(
            value=False,
            description='Z-score across markers',
            disabled=False,
            indent=False,
            tooltip='Normalize each class across selected markers instead of per-marker across classes'
        )
        self.plot_button = Button(
            description='Plot',
            disabled=False,
            button_style='',
            tooltip='Plot the heatmap with dendrogram',
            icon='line-chart'
        )
        self.plot_button.on_click(parent.plot_heatmap)

        self.lock_cutoff_button = Checkbox(
            value=False,
            description='Lock Cutoff',
            disabled=False,
            indent=False
        )

        self.lock_override_button = Button(
            description='Unlock once',
            disabled=False,
            button_style='',
            tooltip='Temporarily allow cutoff edits until the next automatic lock.',
            icon='unlock'
        )

        self.cluster_id_dropdown = Dropdown(
            options=[],
            value=None,
            description='Meta-cluster:',
            disabled=True,
            style={'description_width': 'auto'}
        )

        self.cluster_id_apply_button = Button(
            description='Apply',
            disabled=True,
            button_style='',
            tooltip='Apply the cluster ID',
            icon='check'
        )

        self.cluster_id_apply_button.on_click(parent.apply_new_cluster_id)

        self.rename_cluster_dropdown = Dropdown(
            options=[],
            value=None,
            description='Meta-cluster:',
            disabled=False,
            style={'description_width': 'auto'},
            layout=Layout(width='99%')
        )
        self.rename_cluster_dropdown.observe(parent.on_rename_cluster_selection_change, names='value')

        self.rename_cluster_name = Text(
            value='',
            description='Label:',
            placeholder='Enter display name',
            style={'description_width': 'auto'},
            layout=Layout(width='99%')
        )

        self.rename_cluster_apply_button = Button(
            description='Rename',
            disabled=False,
            button_style='',
            tooltip='Rename selected meta-cluster',
            icon='edit'
        )
        self.rename_cluster_apply_button.on_click(parent.rename_meta_cluster)

        self.new_cluster_name = Text(
            value='',
            description='New label:',
            placeholder='Optional display name',
            style={'description_width': 'auto'},
            layout=Layout(width='99%')
        )

        self.add_cluster_button = Button(
            description='Add meta-cluster',
            disabled=False,
            button_style='',
            tooltip='Create a new meta-cluster option',
            icon='plus'
        )
        self.add_cluster_button.on_click(parent.add_meta_cluster)

        self.remove_cluster_button = Button(
            description='Remove selected',
            disabled=False,
            button_style='',
            tooltip='Remove selected meta-cluster and reassign to unassigned',
            icon='trash'
        )
        self.remove_cluster_button.on_click(parent.remove_meta_cluster)

        self.meta_cluster_registry_box = VBox(
            [],
            layout=Layout(max_height='220px', overflow_y='auto', width='99%')
        )

        self.main_viewer_checkbox = Checkbox(
            value=False,
            description='Main viewer',
            disabled=False,
            indent=False
        )
        
        self.chart_checkbox = Checkbox(
            value=False,
            description='Scatter plot',
            disabled=False,
            indent=False
        )

        self.histogram_checkbox = Checkbox(
            value=False,
            description='Histogram',
            disabled=False,
            indent=False
        )

        self.cell_gallery_checkbox = Checkbox(
            value=False,
            description='Cell Gallery',
            disabled=False,
            indent=False
        )
        self.current_fov_checkbox = Checkbox(
            value=False,
            description='Current FOV',
            disabled=False,
            indent=False
        )
        # Pulls the image's own cell selection into the heatmap (#135) — the
        # opposite direction of ``main_viewer_checkbox`` above.
        self.follow_mv_checkbox = _chart_common.build_follow_selection_checkbox()
        self.follow_mv_checkbox.indent = False
        self.follow_mv_checkbox.observe(parent._on_follow_mv_change, names='value')
        
        self.column_name_text = Text(
            value='new_cluster',
            placeholder='Enter column name',
            description='Column Name:',
            disabled=False,
            style={'description_width': 'auto'}
        )

        self.save_to_cell_table_button = Button(
            description='Save to Cell Table',
            disabled=False,
            button_style='',
            tooltip='Save the current cluster labels to the cell table',
            icon='save'
        )

        self.save_to_cell_table_button.on_click(parent.save_to_cell_table)

        self.overwrite_checkbox = Checkbox(
            value=False,
            description='Overwrite',
            disabled=False,
            indent=False
        )

        # Widgets for tracing cell clusters
        self.trace_cluster_button = Button(
            description='Cluster',
            disabled=False,
            button_style='',
            tooltip='Trace the cluster of the selected cell',
            icon='search'
        )

        self.trace_cluster_button.on_click(parent.trace_cluster)

        self.trace_metacluster_button = Button(
            description='Meta-cluster',
            disabled=False,
            button_style='',
            tooltip='Trace the meta-cluster of the selected cell',
            icon='search'
        )

        self.trace_cluster_button.on_click(parent.trace_metacluster)

class Data:
    def __init__(self):
        self.current_clusters = {
            "index": Observable([])
        }
        self.cluster_colors = {}
        self.meta_cluster_colors = {}
        self.meta_cluster_names = {}
        self.next_meta_cluster_id = 0
        self.g = None

class linked_controls:
    def __init__(self):
        # Legacy widget linkage placeholder kept for interface parity.
        pass