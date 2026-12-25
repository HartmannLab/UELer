# ui_components.py
import ipywidgets as widgets
import importlib
import logging
from pathlib import Path

from IPython.display import display
from types import SimpleNamespace

_logger = logging.getLogger(__name__)

_FileChooserModule = None
try:  # pragma: no cover - optional dependency for richer load dialogs
    _FileChooserModule = importlib.import_module("ipyfilechooser")
except Exception:  # pragma: no cover - executed when ipyfilechooser is unavailable
    _FileChooserModule = None

FileChooser = getattr(_FileChooserModule, "FileChooser", None)

_widget_attr = getattr(widgets, "Widget", None)
if not isinstance(_widget_attr, type):  # pragma: no cover - ensure baseline widget API exists
    class _FallbackWidget:  # type: ignore[override]
        def __init__(self, *args, **kwargs):
            children = kwargs.get("children")
            if children is None and args:
                children = args[0]
            self.children = tuple(children or ())
            self.value = kwargs.get("value")
            self.options = list(kwargs.get("options", ()))
            self.description = kwargs.get("description", "")
            self.disabled = kwargs.get("disabled", False)
            self.layout = kwargs.get("layout")

        def observe(self, *_args, **_kwargs):
            return None

        def on_click(self, *_args, **_kwargs):  # pragma: no cover - parity with ipywidgets API
            return None

        def set_title(self, *_args, **_kwargs):  # pragma: no cover - accordion/tab helper
            return None

    setattr(widgets, "Widget", _FallbackWidget)

Widget = getattr(widgets, "Widget")

Layout = getattr(widgets, "Layout", None)
if Layout is None:  # pragma: no cover - fallback for stripped stubs
    try:
        from ipywidgets.widgets.widget_layout import Layout  # type: ignore
    except Exception:  # pragma: no cover - minimal stand-in when submodule missing
        class Layout:  # type: ignore[override]
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

setattr(widgets, "Layout", Layout)


class _FallbackOutput(Widget):  # pragma: no cover - minimal output widget stand-in
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.outputs = ()

    def clear_output(self, *_args, **_kwargs):
        self.outputs = ()


def _ensure_widget_class(name, *, default=None):
    value = getattr(widgets, name, None)
    if isinstance(value, type):
        return value
    resolved = default or Widget
    if not isinstance(resolved, type):  # pragma: no cover - defensive guard
        resolved = Widget
    setattr(widgets, name, resolved)
    return resolved


SelectMultiple = _ensure_widget_class("SelectMultiple")
FloatSlider = _ensure_widget_class("FloatSlider")
Dropdown = _ensure_widget_class("Dropdown")
VBox = _ensure_widget_class("VBox")
Output = _ensure_widget_class("Output", default=_FallbackOutput)
Checkbox = _ensure_widget_class("Checkbox")
IntText = _ensure_widget_class("IntText")
FloatText = _ensure_widget_class("FloatText")
Text = _ensure_widget_class("Text")
Combobox = _ensure_widget_class("Combobox")
Button = _ensure_widget_class("Button")
HBox = _ensure_widget_class("HBox")
Accordion = _ensure_widget_class("Accordion")
Tab = _ensure_widget_class("Tab")
HTML = _ensure_widget_class("HTML")
ToggleButtons = _ensure_widget_class("ToggleButtons")
ToggleButton = _ensure_widget_class("ToggleButton")
IntSlider = _ensure_widget_class("IntSlider")
TagsInput = _ensure_widget_class("TagsInput")
Image = _ensure_widget_class("Image")
ColorPicker = _ensure_widget_class("ColorPicker")

from .plugin.channel_picker_widget import build_channel_picker  # type: ignore[import-error]
from .plugin.chart import ChartDisplay  # type: ignore[import-error]
from .plugin.cell_gallery import CellGalleryDisplay  # type: ignore[import-error]
from .plugin.heatmap import HeatmapDisplay  # type: ignore[import-error]
from .plugin.plugin_base import PluginBase  # type: ignore[import-error]
from .annotation_display import AnnotationDisplay  # type: ignore[import-error]
from .confirm_dialog import ConfirmDialog  # type: ignore[import-error]
from .data_mapping import KEY_FIELDS, build_key_widget  # type: ignore[import-error]
from .fullscreen_toggle import HOST_CLASS as FULLSCREEN_HOST_CLASS, attach_canvas_fit, build_fullscreen_toggle  # type: ignore[import-error]
from .selection_bar import SelectionBar  # type: ignore[import-error]
from .setup_dialog import SetupDialog  # type: ignore[import-error]
from ueler.viewer.decorators import set_status_ready
from ueler.constants import (  # noqa: E402
    DEFAULT_MASK_COLOR,
    PLOT_BASE_COLOR,
    PREDEFINED_COLORS,
    SELECTION_COLOR,
    SELECTION_FILL_OPACITY,
    SELECTION_OUTLINE_WIDTH,
)
from .frame_encoding import available_frame_formats  # type: ignore[import-error]


#: Width of the side accordions (``Layout(width='6in')``) in CSS pixels.
SIDE_PANEL_PX = 576
#: Width of the button that hides the side column.
SIDE_TOGGLE_PX = 24


def step_selector(selector, delta):
    """Move *selector* by *delta* places in its options; stops at either end.

    Returns whether the value changed. Does nothing while the selector is
    disabled (map mode), so the buttons cannot change the FOV behind the map.
    """
    if getattr(selector, "disabled", False):
        return False
    values = [opt[1] if isinstance(opt, tuple) else opt for opt in (getattr(selector, "options", None) or ())]
    if not values:
        return False
    try:
        index = values.index(selector.value)
    except ValueError:
        return False
    target = index + int(delta)
    if target < 0 or target >= len(values):
        return False
    selector.value = values[target]
    return True


def build_selector_stepper(selector):
    """Previous / next buttons for *selector*, kept disabled at the ends and while it is."""
    previous_button = Button(
        icon='caret-left',
        tooltip='Previous image',
        layout=Layout(width='32px', min_width='32px', padding='0'),
    )
    next_button = Button(
        icon='caret-right',
        tooltip='Next image',
        layout=Layout(width='32px', min_width='32px', padding='0'),
    )

    def sync(_change=None):
        values = [opt[1] if isinstance(opt, tuple) else opt for opt in (getattr(selector, "options", None) or ())]
        locked = bool(getattr(selector, "disabled", False))
        try:
            index = values.index(selector.value)
        except ValueError:
            index = None
        previous_button.disabled = locked or index is None or index <= 0
        next_button.disabled = locked or index is None or index >= len(values) - 1

    previous_button.on_click(lambda _b: step_selector(selector, -1))
    next_button.on_click(lambda _b: step_selector(selector, 1))
    if hasattr(selector, "observe"):
        selector.observe(sync, names=['value', 'options', 'disabled'])
    sync()
    return previous_button, next_button


#: Class of the left control column, for :data:`_LEFT_PANEL_STYLE`.
LEFT_PANEL_CLASS = "ueler-left-panel"

#: The 350 px column holds tables, status lines and, when a widget fails to
#: render, the front end's error box. Clipped at the column's edge, such text
#: lost its end with no way to read it; it now wraps, and what cannot wrap
#: scrolls (the column scrolls sideways instead of hiding the overflow).
#: ``break-word``, not ``anywhere``: ``anywhere`` also lowers an element's
#: minimum width, so a table's cells shrink to one letter per line instead of
#: the table scrolling. The widget error box (ipywidgets 8) is a
#: ``div.jupyter-widgets-error-widget`` holding a ``<pre>``; opened, it gets a
#: fixed inline height and width, hence ``!important``.
_LEFT_PANEL_STYLE = f"""<style>
.{LEFT_PANEL_CLASS} .widget-html-content {{ white-space: normal; overflow-wrap: break-word; }}
.{LEFT_PANEL_CLASS} .jupyter-widgets-error-widget {{ height: auto !important; width: auto !important; max-width: 100%; }}
.{LEFT_PANEL_CLASS} .jupyter-widgets-error-widget pre,
.{LEFT_PANEL_CLASS} .jupyter-widgets.widget-error,
.{LEFT_PANEL_CLASS} .jp-RenderedText pre,
.{LEFT_PANEL_CLASS} .output_subarea pre {{ white-space: pre-wrap; overflow-wrap: break-word; max-width: 100%; }}
</style>"""


def build_left_panel(children, width="350px"):
    """The left control column: scrolls both ways rather than clipping, and wraps long text."""
    style = HTML(value=_LEFT_PANEL_STYLE, layout=Layout(display="none"))
    panel = VBox(
        [*children, style],
        # ``overflow``, not ``overflow_x``/``overflow_y``: ipywidgets 8 dropped those two
        # traits and ignores them with only a deprecation warning (as it does ``gap``).
        layout=Layout(width=width, overflow='auto'),
    )
    add_class = getattr(panel, 'add_class', None)
    if callable(add_class):
        add_class(LEFT_PANEL_CLASS)
    return panel


def _bounded_panel_layout(**overrides):
    """Return a width-constrained layout that avoids edge overflow in panels."""
    props = {
        'width': '100%',
        'max_width': '99%',
        'min_width': '0',
        'box_sizing': 'border-box',
    }
    props.update(overrides)
    return Layout(**props)


def _content_widget_layout(**overrides):
    """Return a content-widget layout that leaves a small padding buffer."""
    props = {
        'width': 'calc(100% - 5px)',
        'max_width': 'calc(100% - 5px)',
        'min_width': '0',
        'box_sizing': 'border-box',
    }
    props.update(overrides)
    return Layout(**props)


def build_wide_plugin_pane(control=None, content=None):
    """Compose the standard left/right layout used in the footer tabs."""
    if control is None and content is None:
        return VBox(children=(), layout=_bounded_panel_layout())

    if control is None:
        return VBox(children=(content,), layout=_bounded_panel_layout(overflow_y='auto'))

    if content is None:
        return VBox(children=(control,), layout=_bounded_panel_layout(overflow_y='auto'))

    # Stack the controls on top of the plot content (#118). The plot content
    # spans the full width below so wide/multi-pair plots (e.g. the scatter
    # matrix) are not squeezed into the space left over next to a fixed-width
    # control column, which cropped data points. The control box itself keeps
    # its ~6in width and is left-aligned within a full-width parent row.
    control_box = VBox(children=(control,), layout=Layout(width='6in', flex='0 0 6in', overflow_y='auto', gap='8px'))
    control_row = HBox(children=(control_box,), layout=Layout(width='100%', justify_content='flex-start'))
    content_box = VBox(children=(content,), layout=Layout(width='100%', flex='1 1 auto', min_width='0', overflow='auto', min_height='360px'))
    return VBox(
        children=(control_row, content_box),
        layout=_bounded_panel_layout(gap='12px', align_items='stretch'),
    )


def collect_wide_plugin_entries(viewer):
    """Inspect active plugins and gather footer-ready layouts."""
    entries = []
    sideplots = getattr(viewer, 'SidePlots', None)
    if sideplots is None:
        return entries

    for attr_name in dir(sideplots):
        plugin = getattr(sideplots, attr_name)
        if not isinstance(plugin, PluginBase):
            continue
        layout_provider = getattr(plugin, 'wide_panel_layout', None)
        if layout_provider is None:
            continue
        layout = layout_provider()
        if not layout:
            continue
        control = layout.get('control') if isinstance(layout, dict) else None
        content = layout.get('content') if isinstance(layout, dict) else None
        title = layout.get('title') if isinstance(layout, dict) else None
        entries.append({
            'attr': attr_name,
            'plugin': plugin,
            'title': title or plugin.displayed_name or attr_name,
            'control': control,
            'content': content
        })

    return entries


def _ensure_bottom_namespace(viewer):
    bottom_ns = getattr(viewer, 'BottomPlots', None)
    if bottom_ns is None:
        bottom_ns = SimpleNamespace()
        viewer.BottomPlots = bottom_ns
    return bottom_ns


def _ensure_pane_cache(viewer):
    pane_cache = getattr(viewer, '_wide_plugin_panes', None)
    if not isinstance(pane_cache, dict):
        pane_cache = {}
        viewer._wide_plugin_panes = pane_cache
    return pane_cache


def _cleanup_bottom_state(bottom_ns, pane_cache, active_attrs):
    for attr in {name for name in vars(bottom_ns) if name not in active_attrs}:
        delattr(bottom_ns, attr)
    for attr in [name for name in pane_cache if name not in active_attrs]:
        pane_cache.pop(attr, None)


def _clear_wide_panel(viewer):
    viewer.wide_plugin_tab.children = ()
    viewer.wide_plugin_tab.selected_index = None
    viewer.wide_plugin_panel.layout.display = 'none'


def _resolve_wide_pane(entry, pane_cache):
    plugin = entry['plugin']
    attr = entry['attr']
    token_getter = getattr(plugin, 'wide_panel_cache_token', None)
    token = token_getter() if callable(token_getter) else None
    cached_pane, cached_token = pane_cache.get(attr, (None, None))
    if cached_pane is None or cached_token != token:
        pane = build_wide_plugin_pane(entry.get('control'), entry.get('content'))
        pane_cache[attr] = (pane, token)
        return pane, False
    return cached_pane, True


def _apply_wide_panel(viewer, entries, tab_children):
    previous_selection = getattr(viewer.wide_plugin_tab, 'selected_index', None)
    viewer.wide_plugin_tab.children = tuple(tab_children)
    for idx, entry in enumerate(entries):
        viewer.wide_plugin_tab.set_title(idx, entry['title'])
    if viewer.wide_plugin_tab.children:
        if previous_selection is not None and previous_selection < len(viewer.wide_plugin_tab.children):
            viewer.wide_plugin_tab.selected_index = previous_selection
        elif getattr(viewer.wide_plugin_tab, 'selected_index', None) is None:
            viewer.wide_plugin_tab.selected_index = 0
    else:
        viewer.wide_plugin_tab.selected_index = None
    viewer.wide_plugin_panel.layout.display = ''


def _restore_heatmap(viewer):
    sideplots = getattr(viewer, 'SidePlots', None)
    heatmap_plugin = getattr(sideplots, 'heatmap_output', None) if sideplots else None
    if isinstance(heatmap_plugin, PluginBase):
        restore_footer = getattr(heatmap_plugin, 'restore_footer_canvas', None)
        if callable(restore_footer):
            restore_footer()
        restore_vertical = getattr(heatmap_plugin, 'restore_vertical_canvas', None)
        if callable(restore_vertical):
            restore_vertical()


def _trigger_cached_plugin_refresh(plugin):
    refresh = getattr(plugin, 'request_cached_wide_panel_refresh', None)
    if not callable(refresh):
        return
    try:
        refresh()
    except Exception:  # pragma: no cover - best effort logging only
        logger = getattr(plugin, 'logger', None)
        log_exception = getattr(logger, 'exception', None) if logger else None
        if callable(log_exception):
            log_exception('Failed to refresh cached wide panel for %s', getattr(plugin, 'displayed_name', plugin))


def update_wide_plugin_panel(viewer, ordering=None):
    if not hasattr(viewer, 'wide_plugin_tab') or not hasattr(viewer, 'wide_plugin_panel'):
        _logger.debug("[wide-plugin] viewer missing wide_plugin_tab or wide_plugin_panel; skipping update")
        return

    entries = collect_wide_plugin_entries(viewer)
    _logger.debug("[wide-plugin] update requested with %d entries", len(entries))
    bottom_ns = _ensure_bottom_namespace(viewer)
    pane_cache = _ensure_pane_cache(viewer)

    active_attrs = {entry['attr'] for entry in entries}
    _cleanup_bottom_state(bottom_ns, pane_cache, active_attrs)

    if not entries:
        _logger.debug('[wide-plugin] no entries found; hiding footer panel')
        _clear_wide_panel(viewer)
        return

    key = ordering or (lambda entry: entry['title'].lower())
    entries = sorted(entries, key=key)

    tab_children = []
    refresh_queue = []
    for entry in entries:
        pane, reused = _resolve_wide_pane(entry, pane_cache)
        tab_children.append(pane)
        setattr(bottom_ns, entry['attr'], entry['plugin'])
        if reused:
            refresh_queue.append(entry['plugin'])
            _logger.debug("[wide-plugin] reused pane for %s", entry['attr'])
        else:
            _logger.debug("[wide-plugin] rebuilt pane for %s", entry['attr'])

    _apply_wide_panel(viewer, entries, tab_children)
    _restore_heatmap(viewer)
    for plugin in refresh_queue:
        _trigger_cached_plugin_refresh(plugin)
    if refresh_queue:
        refreshed = ', '.join(getattr(plugin, 'displayed_name', repr(plugin)) for plugin in refresh_queue)
        _logger.debug('[wide-plugin] triggered cached refresh for: %s', refreshed)


def create_widgets(viewer):
    viewer.ui_component = uicomponents(viewer)

def display_ui(viewer):
    """Display the main UI."""
    # Add a new output widget for charts
    viewer.BottomPlots = BottomPlots()
    viewer.SidePlots = SidePlots()
    allow_plugins = None
    if viewer.cell_table is not None:
        viewer.SidePlots.annotation_display_output = AnnotationDisplay(viewer, 6, 3)
    else:
        # Plugins that work on the images alone; pixel clustering is meant
        # precisely for data without a segmentation or cell table.
        allow_plugins = {"roi_manager_plugin", "export_fovs", "pixel_clustering", "heatmap"}

    viewer.dynamically_load_plugins(allow_plugins=allow_plugins)
    if hasattr(viewer, "setup_attr_observers"):
        viewer.setup_attr_observers()

    # Dynamically create Accordion children
    accordion_children = []
    for attr_name in dir(viewer.SidePlots):
        attr = getattr(viewer.SidePlots, attr_name)
        # Footer-only plugins (#121) render exclusively in the wide-footer panel,
        # so they are not added to the side accordion.
        if getattr(attr, 'footer_only', False):
            continue
        if hasattr(attr, 'ui') and hasattr(attr, 'displayed_name'):
            accordion_children.append(
                Accordion(
                    children=[attr.ui],
                    titles=(attr.displayed_name,),
                    layout=Layout(width='6in')
                )
            )

    viewer.side_plot = VBox(accordion_children) if accordion_children else Output()

    viewer.wide_plugin_tab = Tab(children=[], layout=_bounded_panel_layout())
    viewer.wide_plugin_panel = VBox(
        [viewer.wide_plugin_tab],
        layout=_bounded_panel_layout(
            margin='12px 0 0 0',
            border='1px solid var(--jp-border-color2, #cccccc)',
            padding='8px',
            display='none'
        )
    )

    # Now wrap the container in a Box that makes it scrollable as a whole
    control_panel_stack = VBox(
        [
            viewer.ui_component.control_sections,
            viewer.ui_component.annotation_editor_host,
        ],
        layout=_bounded_panel_layout(gap='8px')
    )

    top_part_widgets = VBox(
        [
            getattr(viewer.ui_component, 'image_selector_row', viewer.ui_component.image_selector),
            viewer.ui_component.map_controls_box,
            control_panel_stack,
            VBox([viewer.ui_component.advanced_settings_accordion]),
        ],
        # Wider content scrolls with the column instead of being cut off.
        layout=_bounded_panel_layout(overflow='auto')
    )

    left_panel_children = [top_part_widgets]
    left_panel_children.append(
        HBox([HTML(value="Status:"), viewer.ui_component.status_bar])
    )

    left_panel = build_left_panel(left_panel_children)

    # Lasso Select lives at the top of the middle (viewer) panel so it reads
    # as a control that acts on the image, not a stray left-panel button (#111).
    lasso_toolbar = viewer.ui_component.selection_bar.row
    center_area = VBox(
        [lasso_toolbar, viewer.image_output, viewer.grid_output],
        layout=Layout()
    )

    # The button that hides the side column sits right against it, and stays
    # at the right edge where the column was while it is hidden.
    side_toggle = viewer.ui_component.side_panel_hidden if accordion_children else None
    ui_children = [left_panel, center_area]
    if side_toggle is not None:
        ui_children.append(VBox(
            [side_toggle],
            layout=Layout(width=f'{SIDE_TOGGLE_PX}px', flex=f'0 0 {SIDE_TOGGLE_PX}px'),
        ))
    ui_children.append(viewer.side_plot)  # the plugin column, on the right
    ui = HBox(ui_children)

    def _side_width_px():
        if side_toggle is None:
            return 0
        return SIDE_TOGGLE_PX + (0 if side_toggle.value else SIDE_PANEL_PX)

    root_children = [ui, viewer.wide_plugin_panel]
    # The full-screen button (#104) sits at the top-left of the root and
    # enlarges the root itself, which it finds by the class added below. It is
    # left out when anywidget cannot render, so the layout is unchanged then.
    viewer.fullscreen_toggle = build_fullscreen_toggle()
    if viewer.fullscreen_toggle is not None:
        root_children.insert(0, HBox(
            [viewer.fullscreen_toggle],
            layout=Layout(justify_content='flex-start', min_height='28px'),
        ))
        # The image figure fills the width the panels leave -- a square by
        # default, the whole screen while enlarged -- so the side column sits
        # at the right edge, and takes the column's width while it is hidden.
        refit_canvas = attach_canvas_fit(
            viewer.fullscreen_toggle,
            viewer,
            side_width_px=_side_width_px,
        )
    else:
        refit_canvas = None

    if side_toggle is not None:
        def _apply_side_panel(change=None):
            hidden = bool(side_toggle.value)
            viewer.side_plot.layout.display = 'none' if hidden else ''
            side_toggle.icon = 'angle-double-left' if hidden else 'angle-double-right'
            side_toggle.tooltip = 'Show the side panel' if hidden else 'Hide the side panel'
            if refit_canvas is not None:
                refit_canvas()
            # A canvas that was hidden can come back blank; the footer panel
            # re-attaches the heatmap the same way.
            if change is not None and not hidden:
                _restore_heatmap(viewer)

        side_toggle.observe(_apply_side_panel, names='value')
        _apply_side_panel()  # the remembered state, restored before display
    # The confirmation modal (#139) is mounted once, here, and hidden until
    # something asks a question. Its scrim is positioned against the browser
    # viewport rather than against this container, so the mount point decides
    # only that it exists -- a dialog mounted in the 350px left panel next to
    # the button that opens it would be clipped to that column.
    confirm_dialog = getattr(viewer.ui_component, 'confirm_dialog', None)
    if confirm_dialog is not None:
        root_children.append(confirm_dialog.view)
    # The guided setup wizard (#142) mounts the same way and for the same
    # reason; it is opened from ``after_all_plugins_loaded``, once per dataset.
    setup_dialog = getattr(viewer.ui_component, 'setup_dialog', None)
    if setup_dialog is not None:
        root_children.append(setup_dialog.view)
    if getattr(viewer, "_debug", False):
        from ueler.viewer.log_console import enable_log_console, build_log_console_panel
        viewer.log_console_handler = enable_log_console()
        root_children.append(build_log_console_panel(viewer.log_console_handler))
    else:
        from ueler.viewer.log_console import disable_log_console
        disable_log_console()

    root = VBox(root_children, layout=Layout(width='100%', max_width='100%', min_width='0', box_sizing='border-box', gap='12px'))
    add_class = getattr(root, 'add_class', None)
    if callable(add_class):
        add_class(FULLSCREEN_HOST_CLASS)

    if hasattr(viewer, 'refresh_bottom_panel'):
        viewer.refresh_bottom_panel()

    # Mark the widget as visible before displaying so that draw_idle() and
    # on_draw-triggered renders are unblocked from this point on.  All renders
    # before this line were silently skipped to prevent deferred ipympl comm
    # events from firing against a hidden canvas and crashing the kernel.
    if hasattr(viewer, '_widget_displayed'):
        viewer._widget_displayed = True

    display(root)

    # The status widget is created showing the "processing" spinner, and only
    # renders started by a view change switch it back (``_render_for_view``).
    # When the browser's first draw finds the view unchanged, nothing else
    # clears it, and the spinner stays next to a fully loaded image until the
    # first pan or zoom. Both entry points (``run_viewer(auto_display=True)``
    # and ``viewer.display()``) come through here.
    set_status_ready(viewer)

class SidePlots:
    def __init__(self):
        pass


class BottomPlots:
    def __init__(self):
        pass

class uicomponents:
    def __init__(self, viewer):
        """Initialize and return all UI widgets."""
        # Initialize cache size input
        self.cache_size_input = IntText(
            value=100,
            description='Cache Size:',
            disabled=False,
            style={'description_width': 'auto'}
        )
        self.cache_size_input.observe(viewer.on_cache_size_change, names='value')

        # Initialize image selector dropdown
        self.image_selector = Dropdown(
            options=viewer.available_fovs,
            value=viewer.available_fovs[0],
            description='Select Image:',
            disabled=False
        )
        self.image_selector.observe(viewer.on_image_change, names='value')
        # Previous / next image buttons beside the dropdown. The dropdown
        # shrinks to leave them room in the 350 px left panel.
        self.image_selector.layout = Layout(flex='1 1 auto', width='auto', min_width='0')
        self.previous_image_button, self.next_image_button = build_selector_stepper(self.image_selector)
        self.image_selector_row = HBox(
            [self.image_selector, self.previous_image_button, self.next_image_button],
            layout=Layout(width='100%', align_items='center', gap='2px'),
        )

        self.lasso_select_toggle = ToggleButton(
            value=False,
            description='Lasso Select',
            button_style='',
            tooltip='Draw a freehand lasso to select cells (one-shot)',
            icon='object-group',
            layout=Layout(width='auto', height='28px'),
        )
        self.lasso_select_toggle.observe(viewer.on_lasso_select_toggle, names='value')
        # The in-line selection bar shares the toggle's row: what is selected,
        # where it went, and lasso messages (ueler/viewer/selection_bar.py).
        self.selection_bar = SelectionBar(self.lasso_select_toggle)

        # Hides the side plugin column (#104 follow-up). It lives on
        # ``ui_component`` so ``widget_states.json`` remembers it like any
        # other setting; ``display_ui`` mounts it against the column and
        # applies it.
        self.side_panel_hidden = ToggleButton(
            value=False,
            description='',
            tooltip='Hide the side panel',
            icon='angle-double-right',
            layout=Layout(width=f'{SIDE_TOGGLE_PX}px', height='28px', padding='0'),
        )

        map_controls_disabled = not (getattr(viewer, "_map_mode_enabled", False) and getattr(viewer, "_map_descriptors", {}))
        self.map_mode_toggle = Checkbox(
            value=False,
            description='Map mode',
            disabled=map_controls_disabled,
            layout=Layout(width='auto'),
            style={'description_width': 'auto'},
        )
        self.map_mode_toggle.observe(viewer.on_map_mode_toggle, names='value')

        self.map_selector = Dropdown(
            options=[],
            value=None,
            description='Select map:',
            disabled=True,
            layout=_content_widget_layout(),
            style={'description_width': 'auto'},
        )
        self.map_selector.observe(viewer.on_map_selector_change, names='value')

        self.map_summary = HTML(value='', layout=_content_widget_layout())
        self.map_controls_box = VBox(
            children=(
                HBox([self.map_mode_toggle], layout=Layout(width='100%')),
                self.map_selector,
                self.map_summary,
            ),
            layout=_bounded_panel_layout(gap='4px')
        )
        if map_controls_disabled:
            self.map_controls_box.layout.display = 'none'

        self.channel_selector_text = HTML(value='Channels:')

        # Initialize channel selector. Uses the searchable, always-scrollable
        # picker from #125 instead of ``TagsInput``, whose native ``<datalist>``
        # popup clipped long channel lists and hid most options.
        self.channel_selector = build_channel_picker(
            allowed_tags=[],  # This will be updated later
            description='Channels:',
            placeholder='Type to filter channels...',
            disabled=False,
            layout=_content_widget_layout()
        )
        self.channel_selector.observe(viewer.on_channel_selection_change, names='value')

        # Containers for channel, mask, and annotation controls
        self.channel_controls_box = VBox(
            layout=_bounded_panel_layout(
                overflow_y='auto',
                overflow_x='hidden',
                gap='6px',
                padding='4px 0',
                max_height='320px'
            )
        )

        self.show_channel_legend_checkbox = Checkbox(
            value=True,
            description='Show channel legend',
            disabled=False,
            layout=_content_widget_layout(),
            style={'description_width': 'auto'}
        )
        self.show_channel_legend_checkbox.observe(viewer.on_channel_legend_toggle, names='value')

        self.channel_legend_box = HTML(
            value='',
            layout=_content_widget_layout(display='none', overflow_x='hidden')
        )

        self.channel_legend_panel = VBox(
            children=(self.show_channel_legend_checkbox, self.channel_legend_box),
            layout=_bounded_panel_layout(gap='4px', padding='4px 0')
        )

        self.grid_view_checkbox = Checkbox(
            value=False,
            description='Channel grid view',
            disabled=False,
            layout=_content_widget_layout(),
            style={'description_width': 'auto'}
        )
        self.grid_view_checkbox.observe(viewer.on_grid_view_toggle, names='value')

        self.no_image_checkbox = Checkbox(
            value=False,
            description='No image (masks only)',
            disabled=not bool(getattr(viewer, 'masks_available', False)),
            layout=_content_widget_layout(),
            style={'description_width': 'auto'}
        )
        self.no_image_checkbox.observe(viewer.on_no_image_toggle, names='value')

        self.mask_controls_box = VBox(
            layout=_bounded_panel_layout(
                overflow_y='auto',
                gap='6px',
                padding='4px 0'
            )
        )

        self.mask_outline_thickness_slider = IntSlider(
            value=1,
            min=1,
            max=10,
            step=1,
            description='Mask outline px:',
            layout=_content_widget_layout(),
            style={'description_width': '150px'},
            continuous_update=False,
        )

        self.no_channels_label = HTML(value='<i>No channels selected.</i>')
        self.no_masks_label = HTML(value='<i>No masks available for this FOV.</i>')
        self.no_annotations_label = HTML(
            value=(
                '<i>No pixel annotations yet.</i> Add a folder of class images named '
                '<code>&lt;fov&gt;_&lt;name&gt;.tiff</code> below, or call '
                '<code>viewer.add_pixel_annotations(...)</code> in the notebook.'
            )
        )
        self.empty_controls_placeholder = HTML(value='<i>No viewer controls are available.</i>')
        self.marker_set_dropdown = Dropdown(
            options=[],  # Will be populated with marker set names
            value=None,
            description='Marker Set:',
            disabled=False,
            layout=_content_widget_layout(),
            style={'description_width': '95px'},
        )
        self.marker_set_name_input = Text(
            value='',
            placeholder='Enter marker set name',
            description='Set Name:',
            disabled=False,
            layout=_content_widget_layout(),
            style={'description_width': '95px'},
        )

        self.load_marker_set_button = Button(
            description='Load Marker Set',
            disabled=False,
            button_style='',
            tooltip='Load the selected marker set',
            icon='folder-open',
            layout=Layout(width='auto', min_width='0', flex='1 1 140px', box_sizing='border-box')
        )
        self.load_marker_set_button.on_click(viewer.load_marker_set)

        self.save_marker_set_button = Button(
            description='Save Marker Set',
            disabled=False,
            button_style='',
            tooltip='Save the current configuration as a new marker set',
            icon='save',
            layout=Layout(width='auto', min_width='0', flex='1 1 140px', box_sizing='border-box')
        )
        self.save_marker_set_button.on_click(viewer.save_marker_set)

        self.update_marker_set_button = Button(
            description='Update Marker Set',
            disabled=False,
            button_style='',
            tooltip='Update the selected marker set with current settings',
            icon='refresh',
            layout=Layout(width='auto', min_width='0', flex='1 1 140px', box_sizing='border-box')
        )
        self.update_marker_set_button.on_click(viewer.update_marker_set)

        self.delete_marker_set_button = Button(
            description='Delete Marker Set',
            disabled=False,
            button_style='danger',
            tooltip='Delete the selected marker set',
            icon='trash',
            layout=Layout(width='auto', min_width='0', flex='1 1 140px', box_sizing='border-box')
        )
        self.delete_marker_set_button.on_click(viewer.delete_marker_set)

        # Deleting a marker set is guarded by a modal instead of a checkbox
        # further down the panel (#139), so the question arrives with the click
        # and names the set it is about to throw away.
        self.confirm_dialog = ConfirmDialog()
        self.setup_dialog = SetupDialog()

        channel_selector_layout = _bounded_panel_layout(gap='4px')
        self.channel_selection_panel = VBox(
            children=(
                self.channel_selector_text,
                self.channel_selector,
            ),
            layout=channel_selector_layout,
        )

        marker_set_pickers = VBox(
            children=(
                self.marker_set_dropdown,
                self.marker_set_name_input,
            ),
            layout=_bounded_panel_layout(gap='4px')
        )

        # What the panel holds and what the last button did; filled by
        # ImageMaskViewer.refresh_marker_set_panel. Listed in UICOMPNENTS_SKIP,
        # so its text is not saved with the widget settings.
        self.marker_set_hint = HTML(value='', layout=_content_widget_layout())

        marker_set_buttons = HBox(
            children=(
                self.load_marker_set_button,
                self.update_marker_set_button,
                self.save_marker_set_button,
                self.delete_marker_set_button,
            ),
            layout=_content_widget_layout(gap='6px', flex_flow='row wrap', align_items='stretch')
        )

        self.marker_set_controls_panel = VBox(
            children=(
                marker_set_pickers,
                self.marker_set_hint,
                marker_set_buttons,
            ),
            layout=_bounded_panel_layout(gap='6px')
        )

        self.channel_section_panel = VBox(
            children=(
                self.channel_selection_panel,
                self.marker_set_controls_panel,
                self.no_image_checkbox,
                self.channel_controls_box,
                self.channel_legend_panel,
                self.grid_view_checkbox,
            ),
            layout=_bounded_panel_layout(gap='10px')
        )

        self.control_sections = Accordion(
            children=(self.channel_section_panel,),
            layout=Layout(width='98%', overflow_y='hidden')
        )
        self.control_sections.set_title(0, 'Channels')

        self.annotation_editor_host = VBox(
            layout=_bounded_panel_layout(padding='8px 0 0 0')
        )
        # Initialize enable downsample checkbox
        self.pixel_size_inttext = IntText(
            value=390,
            description='Pixel Size (nm):',
            disabled=False,
            style={'description_width': 'auto'}
        )
        self.pixel_size_inttext.observe(viewer.on_pixel_size_change, names='value')
        self.enable_downsample_checkbox = Checkbox(
            value=True,
            description='Downsample',
            disabled=False,
            style={'description_width': 'auto'}
        )
        # Image format of the frames that replace most of the canvas. PNG is
        # lossless; JPEG and WebP are several times smaller, which matters on
        # a slow link to a remote kernel (ueler/viewer/frame_encoding.py).
        frame_formats = available_frame_formats()
        self.frame_format_dropdown = Dropdown(
            options=[(label, value) for value, label in frame_formats.items()],
            value="png",
            description='Frame format:',
            style={'description_width': 'auto'},
            tooltip="Format of the image frames sent to the browser. JPEG/WebP: much smaller, slightly lossy; for remote sessions.",
        )
        self.frame_format_dropdown.observe(viewer.on_frame_format_change, names='value')

        # The data-mapping keys are dropdowns, not free text (#142). Each one
        # starts holding only its own default -- a Dropdown rejects a value
        # outside its options, and nothing is loaded yet -- and is repopulated
        # from the real columns and mask suffixes by
        # ``viewer.refresh_data_mapping_options()``. See
        # ``ueler/viewer/data_mapping.py`` for the rule that keeps replacing the
        # options from changing an answer the user already gave.
        # ``Combobox``, not ``Dropdown``: the options are a suggestion list, not
        # a constraint.  A dropdown is only as good as the options it was given,
        # and discovery can legitimately come up short -- an unreadable masks
        # folder, a scan that ran out of its budget, a column named something no
        # heuristic would guess.  A dropdown in that state offers one wrong value
        # and no way to type the right one, which is a worse failure than the
        # free text this replaced (#142 follow-up).  ``ensure_option=False`` is
        # the trait that keeps the field typeable and is stated rather than
        # inherited, so a later edit has to mean it.
        for field in KEY_FIELDS:
            widget = build_key_widget(Combobox, field)
            widget.observe(viewer.on_key_change, names='value')
            setattr(self, field.attribute, widget)

        # The optional batch key and the correction that uses it (see
        # ``BATCH_KEY`` in data_mapping.py for why it is never pre-filled).
        self.batch_key = Combobox(
            options=[],
            value='',
            placeholder='none: one batch',
            description='Batch key:',
            ensure_option=False,
            continuous_update=False,
            tooltip="Cell-table column saying which slide, run or patient a cell came from. Used only by Correct batches.",
        )
        self.batch_key.observe(viewer.on_key_change, names='value')
        self.batch_markers_select = SelectMultiple(
            options=[],
            value=(),
            rows=6,
            description='Markers:',
            tooltip="Columns to correct; each gets a <marker>_combat copy. Ctrl/Cmd-click to choose several.",
            layout=Layout(width='auto'),
        )
        self.batch_arcsinh_checkbox = Checkbox(
            value=False,
            description='arcsinh(x / cofactor) first',
            tooltip="For raw intensities. The corrected columns stay on the arcsinh scale.",
            style={'description_width': 'initial'},
        )
        self.batch_cofactor_input = FloatText(value=5.0, description='Cofactor:', layout=Layout(width='160px'))
        self.batch_overwrite_checkbox = Checkbox(
            value=False,
            description='Replace existing _combat columns',
            style={'description_width': 'initial'},
        )
        self.batch_correct_button = Button(
            description='Correct batches',
            button_style='primary',
            tooltip="Write ComBat-corrected copies of the chosen markers, grouped by the batch key.",
        )
        self.batch_correct_button.on_click(viewer.correct_batches_from_ui)
        self.batch_status = HTML(
            value="<i>Choose a <b>Batch key</b> and the markers, then click <b>Correct batches</b>. "
            "New <code>&lt;marker&gt;_combat</code> columns are added; the raw ones are kept.</i>"
        )
        # Also shown, open, by the setup dialog's optional Batches step.
        self.batch_correction_box = VBox([
            self.batch_markers_select,
            HBox([self.batch_arcsinh_checkbox, self.batch_cofactor_input]),
            self.batch_overwrite_checkbox,
            self.batch_correct_button,
            self.batch_status,
        ])
        self.batch_correction_section = Accordion(
            children=[self.batch_correction_box],
            titles=('Correct batches (ComBat)',),
            selected_index=None,
        )

        # Opens the setup dialog again with every step that applies, for a
        # setting met only after the first run (the batch key, say).
        self.rerun_setup_button = Button(
            description='Run setup again',
            icon='list-ol',
            tooltip="Open the setup dialog again: pixel size, the mapping keys and the optional batch correction.",
            layout=Layout(width='auto', margin='0 0 6px 0'),
        )
        self.rerun_setup_button.on_click(viewer.rerun_setup_dialog)

        identifiers_VBox = VBox([
            self.rerun_setup_button,
            self.x_key,
            self.y_key,
            self.mask_key,
            self.label_key,
            self.fov_key,
            self.batch_key,
            self.batch_correction_section,
            ])
        
        display_settings_VBox = VBox([
            self.cache_size_input,
            self.pixel_size_inttext,
            self.enable_downsample_checkbox,
            self.frame_format_dropdown,
        ])

        # How a selection looks (ueler/viewer/selection_style.py). Widget
        # attributes of this object, so they are saved and restored with the
        # other settings; each change redraws the selection everywhere.
        colour_style = {'description_width': '150px'}
        self.selection_color_picker = ColorPicker(
            value=SELECTION_COLOR,
            concise=False,
            description='Selection colour',
            tooltip="Colour of selected cells in the image, the plots and the Gallery.",
            style=colour_style,
        )
        self.selection_outline_width_slider = IntSlider(
            value=SELECTION_OUTLINE_WIDTH,
            min=1,
            max=8,
            step=1,
            description='Selection outline (px)',
            tooltip="Outline width of a selected cell at full resolution; thinner when zoomed out, like mask outlines.",
            continuous_update=False,
            style=colour_style,
        )
        self.selection_fill_opacity_slider = FloatSlider(
            value=SELECTION_FILL_OPACITY,
            min=0.0,
            max=1.0,
            step=0.05,
            description='Selection fill',
            tooltip="Opacity of the tint inside a selected cell; 0 draws the outline only.",
            continuous_update=False,
            readout_format='.2f',
            style=colour_style,
        )
        self.default_mask_color_dropdown = Dropdown(
            options=list(PREDEFINED_COLORS.keys()),
            value=DEFAULT_MASK_COLOR,
            description='Default mask colour',
            tooltip="Colour of a mask with no colour of its own. Masks still in the previous default follow a change.",
            style=colour_style,
        )
        self.plot_base_color_picker = ColorPicker(
            value=PLOT_BASE_COLOR,
            concise=False,
            description='Plot base colour',
            tooltip="Colour of unselected points and bars in the scatter and histogram.",
            style=colour_style,
        )
        for style_widget in (
            self.selection_color_picker,
            self.selection_outline_width_slider,
            self.selection_fill_opacity_slider,
            self.plot_base_color_picker,
        ):
            style_widget.observe(viewer.on_selection_style_change, names='value')
        self.default_mask_color_dropdown.observe(viewer.on_default_mask_color_change, names='value')

        selection_colours_VBox = VBox([
            self.selection_color_picker,
            self.selection_outline_width_slider,
            self.selection_fill_opacity_slider,
            self.default_mask_color_dropdown,
            self.plot_base_color_picker,
        ])

        # The inner tab holds collapsible sections, so a new group of settings
        # adds one closed line instead of lengthening a single list.
        self.advanced_settings_sections = Accordion(
            children=[display_settings_VBox, selection_colours_VBox],
            titles=('Display and performance', 'Selection and colours'),
            selected_index=None,
        )

        self.advanced_settings_tabs = Tab(
            children=[identifiers_VBox, self.advanced_settings_sections],
            titles=('Data mapping','Advanced Settings')
        )

        self.advanced_settings_accordion = Accordion(
            children=[self.advanced_settings_tabs],
            titles=('Advanced Settings',),
            selected_index=None
        )

        self.status_bar = Image(
            value=viewer._status_image["processing"],
            format='gif',
            width=225,
            height=30,
        )

        # Initialize dictionaries to hold controls for each channel and mask
        self.color_controls = {}
        self.contrast_min_controls = {}
        self.contrast_max_controls = {}
        self.channel_visibility_controls = {}
        self.mask_color_controls = {}
        self.mask_display_controls = {}
        # Rows of the channel and mask sections, built once and reused (see
        # ImageMaskViewer._rebuild_controls).
        self.channel_group_controls = {}
        self.mask_row_controls = {}

        # Annotation controls (initially disabled until annotations are detected)
        self.annotation_controls_header = HTML(value='<b>Pixel annotations</b>')
        self.annotation_controls_box = VBox(
            layout=_bounded_panel_layout(
                overflow_y='auto',
                gap='6px',
                padding='4px 0'
            )
        )

        self.annotation_display_checkbox = Checkbox(
            value=False,
            description='Show annotation',
            disabled=True,
            layout=Layout(width='auto'),
            style={'description_width': 'auto'}
        )
        self.annotation_display_checkbox.observe(viewer.on_annotation_toggle, names='value')
        # Shown when the FOV on screen (or the map) has no pixel annotation but
        # other FOVs do: names them, so a greyed-out checkbox is not taken for a lost result.
        self.annotation_location_note = HTML(value='', layout=Layout(display='none'))

        self.annotation_selector = Dropdown(
            options=[],
            value=None,
            description='Annotation:',
            disabled=True,
            layout=_content_widget_layout(),
            style={'description_width': 'auto'}
        )
        self.annotation_selector.observe(viewer.on_annotation_selection_change, names='value')

        self.annotation_alpha_slider = FloatSlider(
            value=0.5,
            min=0.0,
            max=1.0,
            step=0.05,
            description='Fill alpha:',
            disabled=True,
            continuous_update=False,
            layout=_content_widget_layout(),
            style={'description_width': 'auto'}
        )
        self.annotation_alpha_slider.observe(viewer.on_annotation_alpha_change, names='value')

        self.annotation_label_mode = Dropdown(
            options=[('Class IDs', 'id'), ('Labels', 'label')],
            value='id',
            description='Legend labels:',
            disabled=True,
            layout=_content_widget_layout(),
            style={'description_width': 'auto'}
        )
        self.annotation_label_mode.observe(viewer.on_annotation_label_mode_change, names='value')

        self.annotation_edit_button = Button(
            description='Edit palette…',
            disabled=True,
            tooltip='Adjust colors for annotation classes',
            icon='paint-brush',
            layout=Layout(width='auto')
        )
        self.annotation_edit_button.on_click(viewer.on_edit_annotation_palette)

        # Add a folder of <fov>_<name>.tiff class images while the viewer runs.
        if FileChooser is not None:
            self.annotation_add_picker = FileChooser(str(Path.cwd()), show_only_dirs=True)
            self.annotation_add_path_input = None
        else:
            self.annotation_add_picker = None
            self.annotation_add_path_input = Text(
                description='Folder:',
                placeholder='path/to/annotations',
                layout=_content_widget_layout(),
                style={'description_width': 'auto'},
            )
        self.annotation_add_button = Button(
            description='Add folder',
            icon='folder-open',
            tooltip='Show the <fov>_<name>.tiff class images in this folder as pixel annotations',
            layout=Layout(width='auto'),
        )
        self.annotation_add_feedback = HTML(value='')
        self.annotation_add_box = VBox(
            [
                w
                for w in (
                    HTML(value='<b>Add pixel annotations</b>'),
                    self.annotation_add_picker,
                    self.annotation_add_path_input,
                    self.annotation_add_button,
                    self.annotation_add_feedback,
                )
                if w is not None
            ],
            layout=Layout(gap='6px', padding='6px 0 0 0'),
        )

        self.annotation_palette_name_input = Text(description='Name:', placeholder='My palette')
        self.annotation_palette_save_button = Button(description='Save palette', icon='save')

        self.annotation_palette_folder_display = Text(
            description='Folder:',
            value='',
            disabled=True,
            layout=Layout(width='70%'),
            style={'description_width': 'auto'}
        )
        self.annotation_palette_change_folder_button = Button(description='Change location', icon='folder-open')
        annotation_folder_header = HBox([
            self.annotation_palette_folder_display,
            self.annotation_palette_change_folder_button,
        ])

        self.annotation_palette_manual_input = Text(description='Override:', placeholder='path/to/folder')
        self.annotation_palette_manual_apply = Button(description='Use override', button_style='info')
        self.annotation_palette_manual_cancel = Button(description='Cancel', button_style='warning')
        self.annotation_palette_manual_box = VBox(
            [
                self.annotation_palette_manual_input,
                HBox([
                    self.annotation_palette_manual_apply,
                    self.annotation_palette_manual_cancel,
                ], layout=Layout(gap='6px')),
            ],
            layout=Layout(display='none', padding='0.5rem 0 0 0', gap='6px'),
        )

        annotation_save_children = [
            annotation_folder_header,
            self.annotation_palette_manual_box,
            self.annotation_palette_name_input,
            self.annotation_palette_save_button,
        ]
        self.annotation_palette_save_box = VBox(annotation_save_children, layout=Layout(gap='6px'))

        default_palette_folder = str(Path.cwd())
        if FileChooser is not None:
            self.annotation_palette_load_picker = FileChooser(default_palette_folder)
            self.annotation_palette_load_picker.filter_pattern = '*.pixelannotations.json'
            self.annotation_palette_load_path_input = None
        else:
            self.annotation_palette_load_picker = None
            self.annotation_palette_load_path_input = Text(
                description='File:',
                placeholder='path/to/file.pixelannotations.json',
                layout=_content_widget_layout(),
                style={'description_width': 'auto'}
            )
        self.annotation_palette_load_button = Button(description='Load file', icon='upload')

        annotation_load_children = []
        if self.annotation_palette_load_picker is not None:
            annotation_load_children.append(self.annotation_palette_load_picker)
        if self.annotation_palette_load_path_input is not None:
            annotation_load_children.append(self.annotation_palette_load_path_input)
        annotation_load_children.append(self.annotation_palette_load_button)
        self.annotation_palette_load_box = VBox(annotation_load_children, layout=Layout(gap='6px'))

        self.annotation_palette_saved_sets_dropdown = Dropdown(
            description='Saved sets:',
            options=[('No saved sets', '')],
            layout=_content_widget_layout(),
            style={'description_width': 'auto'}
        )
        self.annotation_palette_apply_saved_button = Button(description='Apply set')
        self.annotation_palette_overwrite_button = Button(description='Overwrite')
        self.annotation_palette_delete_button = Button(description='Delete', button_style='danger')

        annotation_manage_row = HBox(
            [
                self.annotation_palette_apply_saved_button,
                self.annotation_palette_overwrite_button,
                self.annotation_palette_delete_button,
            ],
            layout=Layout(gap='6px')
        )
        self.annotation_palette_manage_box = VBox(
            [
                self.annotation_palette_saved_sets_dropdown,
                annotation_manage_row,
            ],
            layout=Layout(gap='6px')
        )

        self.annotation_palette_tab = Tab(
            children=[
                self.annotation_palette_save_box,
                self.annotation_palette_load_box,
                self.annotation_palette_manage_box,
            ]
        )
        self.annotation_palette_tab.set_title(0, 'Save')
        self.annotation_palette_tab.set_title(1, 'Load')
        self.annotation_palette_tab.set_title(2, 'Manage')

        self.annotation_palette_feedback = Output(
            layout=Layout(max_height='120px', overflow_y='auto')
        )
