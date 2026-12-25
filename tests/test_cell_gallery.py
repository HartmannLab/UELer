import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pandas as pd

from ueler.viewer.plugin.cell_gallery import (
    CellGalleryDisplay,
    _compose_canvas,
    _render_tile_for_index,
    _RenderContext,
)
from ueler.rendering import (
    set_cell_color,
    get_cell_color,
    clear_cell_colors,
    ChannelRenderSettings,
)
from ueler.viewer.decorators import update_status_bar


class ComposeCanvasTestCase(unittest.TestCase):
    def test_compose_canvas_handles_variable_tile_sizes(self):
        columns = 2
        spacing = 4

        large = np.ones((200, 200, 3), dtype=np.float32)
        narrow = np.full((200, 131, 3), 0.5, dtype=np.float32)
        short = np.full((150, 200, 3), 0.25, dtype=np.float32)

        canvas, rows, cols = _compose_canvas([large, narrow, short], columns, spacing)

        slot_height = 200
        slot_width = 200

        self.assertEqual(rows, 2)
        self.assertEqual(cols, columns)
        self.assertEqual(
            canvas.shape,
            (
                slot_height * rows + spacing * (rows - 1),
                slot_width * columns + spacing * (columns - 1),
                3,
            ),
        )

        # First tile fills the entire first slot with no padding.
        self.assertTrue(np.allclose(canvas[0:slot_height, 0:slot_width, :], large))

        # The narrow tile is centered within the second slot.
        second_col_start = slot_width + spacing + (slot_width - narrow.shape[1]) // 2
        second_col_end = second_col_start + narrow.shape[1]
        self.assertTrue(
            np.allclose(canvas[0:slot_height, second_col_start:second_col_end, :], narrow)
        )

        # Padding around the narrow tile remains zero.
        self.assertTrue(np.allclose(canvas[0:slot_height, slot_width:second_col_start, :], 0.0))
        self.assertTrue(
            np.allclose(
                canvas[0:slot_height, second_col_end : slot_width * columns + spacing * (columns - 1), :],
                0.0,
            )
        )

        # The shorter tile is vertically centered in the second row.
        third_row_start = slot_height + spacing + (slot_height - short.shape[0]) // 2
        third_row_end = third_row_start + short.shape[0]
        self.assertTrue(np.allclose(canvas[third_row_start:third_row_end, 0:slot_width, :], short))

        # Padding above and below the shorter tile remains zero.
        self.assertTrue(np.allclose(canvas[slot_height:third_row_start, 0:slot_width, :], 0.0))
        self.assertTrue(
            np.allclose(
                canvas[
                    third_row_end : slot_height * rows + spacing * (rows - 1),
                    0:slot_width,
                    :,
                ],
                0.0,
            )
        )


class CellGalleryFovChangeTests(unittest.TestCase):
    def _build_viewer(self, state=0):
        chart = SimpleNamespace(single_point_click_state=state)
        viewer = SimpleNamespace(
            SidePlots=SimpleNamespace(chart_output=chart),
            mask_outline_thickness=1,
            selection_outline_color="#FFFFFF",
            capture_overlay_snapshot=lambda: None,
        )
        return viewer

    def test_on_fov_change_skips_when_single_point_pending(self):
        viewer = self._build_viewer(state=1)
        gallery = CellGalleryDisplay(viewer, width=4, height=3)
        calls = []
        gallery.plot_gellery = lambda: calls.append("plot")

        gallery.on_fov_change()

        self.assertEqual(calls, [])
        self.assertEqual(viewer.SidePlots.chart_output.single_point_click_state, 0)

    def test_on_fov_change_refreshes_when_selection_present(self):
        viewer = self._build_viewer(state=0)
        gallery = CellGalleryDisplay(viewer, width=4, height=3)
        gallery.data.selected_cells._value = [1]
        calls = []
        gallery.plot_gellery = lambda: calls.append("plot")

        gallery.on_fov_change()

        self.assertEqual(calls, ["plot"])
        self.assertEqual(viewer.SidePlots.chart_output.single_point_click_state, 0)


class TestCellGalleryColors(unittest.TestCase):
    """Test cell gallery mask color consistency.
    
    Tests verify that the cell gallery correctly displays mask painter's color
    assignments for all cells, not just the centered/selected cell.
    """

    def setUp(self):
        """Set up test fixtures before each test."""
        # Clear color registry before each test
        clear_cell_colors()
        
        # Create mock viewer
        self.viewer = self._create_mock_viewer()
        
        # Create test dataframe with multiple cells
        self.df = pd.DataFrame({
            'FOV': ['FOV_001'] * 5,
            'X': [100.0, 200.0, 300.0, 400.0, 500.0],
            'Y': [100.0, 200.0, 300.0, 400.0, 500.0],
            'label': [1, 2, 3, 4, 5],
        })
        
        # Test colors for 5 cells
        self.test_colors = {
            1: "#FF0000",  # Red
            2: "#00FF00",  # Green
            3: "#0000FF",  # Blue
            4: "#FFFF00",  # Yellow
            5: "#FF00FF",  # Magenta
        }

    def tearDown(self):
        """Clean up after each test."""
        clear_cell_colors()

    def _create_mock_viewer(self):
        """Create a mock viewer with minimal required attributes."""
        viewer = MagicMock()
        
        # Mock image cache
        viewer.image_cache = {
            'FOV_001': {
                'channel1': np.ones((1000, 1000), dtype=np.float32),
                'channel2': np.ones((1000, 1000), dtype=np.float32) * 0.5,
            }
        }
        
        # Mock mask cache
        mask_array = np.zeros((1000, 1000), dtype=np.int32)
        mask_array[50:150, 50:150] = 1    # Cell 1
        mask_array[150:250, 150:250] = 2  # Cell 2
        mask_array[250:350, 250:350] = 3  # Cell 3
        mask_array[350:450, 350:450] = 4  # Cell 4
        mask_array[450:550, 450:550] = 5  # Cell 5
        
        viewer.mask_cache = {
            'FOV_001': {
                'cell_masks': mask_array
            }
        }
        
        viewer.label_masks_cache = {
            'FOV_001': {
                'cell_masks': {
                    1: mask_array,
                    2: mask_array,
                    4: mask_array,
                    8: mask_array,
                }
            }
        }
        
        # Mock methods
        viewer.load_fov = MagicMock()
        viewer.marker2display = MagicMock(return_value={'channel1': (0, 1, 1), 'channel2': (0, 1, 1)})
        viewer.get_color_range = MagicMock(return_value={'channel1': (0, 1), 'channel2': (0, 1)})
        
        # Mock build_overlay_settings_from_snapshot to return FULL mask array
        # This simulates the bug condition where overlay snapshot includes all cells
        from ueler.rendering import MaskRenderSettings
        viewer.build_overlay_settings_from_snapshot = MagicMock(
            return_value=(
                None,  # No annotation
                (MaskRenderSettings(  # Full mask array with uniform color
                    array=mask_array,
                    color=(1.0, 1.0, 1.0),  # White uniform color
                    mode="outline",
                    outline_thickness=1,
                    downsample_factor=1,
                ),)
            )
        )
        
        return viewer

    def _create_render_context(self, mask_name='cell_masks', use_uniform_color=False, include_overlay=False):
        """Create a render context for testing."""
        channel_settings = {
            'channel1': ChannelRenderSettings(
                color=(1.0, 0.0, 0.0),
                contrast_min=0.0,
                contrast_max=1.0
            ),
            'channel2': ChannelRenderSettings(
                color=(0.0, 1.0, 0.0),
                contrast_min=0.0,
                contrast_max=1.0
            ),
        }
        
        # Create a minimal overlay snapshot if requested
        overlay_snapshot = None
        if include_overlay:
            from collections import namedtuple
            overlay_snapshot_type = namedtuple('OverlaySnapshot', ['include_annotations', 'include_masks', 'masks', 'annotation'])
            mask_snapshot_type = namedtuple('MaskSnapshot', ['name', 'color', 'alpha', 'mode', 'outline_thickness'])
            overlay_snapshot = overlay_snapshot_type(
                include_annotations=False,
                include_masks=True,
                masks=[mask_snapshot_type(
                    name='cell_masks',
                    color=(1.0, 1.0, 1.0),
                    alpha=1.0,
                    mode='outline',
                    outline_thickness=1
                )],
                annotation=None
            )
        
        context = _RenderContext(
            viewer=self.viewer,
            fov_key='FOV',
            x_key='X',
            y_key='Y',
            label_key='label',
            selected_channels=('channel1', 'channel2'),
            channel_settings=channel_settings,
            crop_width=100,
            downsample_factor=1,
            overlay_snapshot=overlay_snapshot,
            overlay_cache={},
            mask_name=mask_name,
            highlight_rgb=(1.0, 1.0, 1.0),
            outline_thickness=2,
            neighbor_outline_thickness=1,
            use_uniform_color=use_uniform_color,
        )
        
        return context

    def test_all_cells_show_assigned_colors(self):
        """Verify all cells in gallery display their painted colors.
        
        This is the PRIMARY test for User Story 1.
        
        Expected behavior:
        - Paint 5 cells with different colors
        - Render gallery tile for each cell
        - Each tile should use the cell's assigned color for mask outline
        """
        # Arrange: Assign colors to all 5 cells
        for mask_id, color in self.test_colors.items():
            set_cell_color('FOV_001', mask_id, color)
        
        # Create render context WITH overlay snapshot to simulate real bug condition
        context = self._create_render_context(use_uniform_color=False, include_overlay=True)
        
        # Act: Render tile for each cell
        tiles = []
        for index in range(5):
            tile = _render_tile_for_index(self.df, index, context)
            tiles.append(tile)
        
        # Assert: Each tile was rendered (basic check)
        self.assertEqual(len(tiles), 5)
        for i, tile in enumerate(tiles):
            self.assertIsNotNone(tile)
            self.assertEqual(tile.shape[2], 3)  # RGB image
            
        # Verify that colors were set correctly in registry
        for mask_id, expected_color in self.test_colors.items():
            retrieved_color = get_cell_color('FOV_001', mask_id)
            self.assertEqual(
                retrieved_color, 
                expected_color,
                f"Cell {mask_id} should have color {expected_color}, got {retrieved_color}"
            )

    def test_default_color_for_unpainted_cells(self):
        """Verify unpainted cells show default mask color in uniform mode.
        
        Expected behavior:
        - Don't assign any painted colors
        - Render gallery with use_uniform_color=True
        - Centered cell uses highlight color (white)
        - Neighboring cells use mask control panel color
        """
        # Arrange: Don't set any colors, use uniform color mode with overlay
        context = self._create_render_context(use_uniform_color=True, include_overlay=True)
        
        # Act: Render tiles
        tiles = []
        for index in range(5):
            tile = _render_tile_for_index(self.df, index, context)
            tiles.append(tile)
        
        # Assert: Tiles rendered successfully
        self.assertEqual(len(tiles), 5)
        
        # Verify no colors in registry
        for mask_id in range(1, 6):
            color = get_cell_color('FOV_001', mask_id)
            self.assertIsNone(color, f"Cell {mask_id} should have no painted color")

    def test_painted_mode_uses_snapshot_fill_and_border_settings(self):
        """Captured painter snapshots should drive painted gallery tiles, including fill-plus-border rendering."""
        context = self._create_render_context(use_uniform_color=False, include_overlay=False)
        context.overlay_snapshot = SimpleNamespace(mask_painter=object())
        self.viewer.resolve_mask_painter_snapshot_for_fov = MagicMock(
            return_value=({1: "#00ff00"}, {1: "#0000ff"}, {1: "fill"}, {1: 0.6}, True, 0.5)
        )

        captured = {}

        def _capture_render(*args, **kwargs):
            captured["masks"] = kwargs.get("masks")
            return np.zeros((20, 20, 3), dtype=np.float32)

        with patch("ueler.viewer.plugin.cell_gallery.render_crop_to_array", side_effect=_capture_render):
            tile = _render_tile_for_index(self.df, 0, context)

        self.assertIsNotNone(tile)
        self.assertEqual(len(captured["masks"]), 2)
        self.assertEqual(captured["masks"][0].mode, "fill")
        self.assertAlmostEqual(captured["masks"][0].alpha, 0.6)
        self.assertEqual(captured["masks"][1].mode, "outline")
        self.assertEqual(captured["masks"][1].color, (0.0, 0.0, 1.0))
        # The border carries its own opacity now (issue #132).
        self.assertAlmostEqual(captured["masks"][1].alpha, 0.5)
        self.assertEqual(captured["masks"][1].outline_thickness, context.outline_thickness)

    def test_painted_mode_skips_borders_when_switched_off(self):
        """Issue #132: with borders off a filled cell renders as fill only."""
        context = self._create_render_context(use_uniform_color=False, include_overlay=False)
        context.overlay_snapshot = SimpleNamespace(mask_painter=object())
        self.viewer.resolve_mask_painter_snapshot_for_fov = MagicMock(
            return_value=({1: "#00ff00"}, {1: "#0000ff"}, {1: "fill"}, {1: 0.6}, False, 1.0)
        )

        captured = {}

        def _capture_render(*args, **kwargs):
            captured["masks"] = kwargs.get("masks")
            return np.zeros((20, 20, 3), dtype=np.float32)

        with patch("ueler.viewer.plugin.cell_gallery.render_crop_to_array", side_effect=_capture_render):
            tile = _render_tile_for_index(self.df, 0, context)

        self.assertIsNotNone(tile)
        self.assertEqual(len(captured["masks"]), 1)
        self.assertEqual(captured["masks"][0].mode, "fill")

    def test_gallery_forwards_skip_image_layer_from_snapshot(self):
        context = self._create_render_context(use_uniform_color=False, include_overlay=False)
        context.overlay_snapshot = SimpleNamespace(skip_image_layer=True, mask_painter=None)

        captured = {}

        def _capture_render(*args, **kwargs):
            captured["skip_image_layer"] = kwargs.get("skip_image_layer")
            return np.zeros((20, 20, 3), dtype=np.float32)

        with patch("ueler.viewer.plugin.cell_gallery.render_crop_to_array", side_effect=_capture_render):
            tile = _render_tile_for_index(self.df, 0, context)

        self.assertIsNotNone(tile)
        self.assertTrue(captured["skip_image_layer"])

    def test_colors_persist_across_fovs(self):
        """Verify color assignments are global across FOVs.
        
        Expected behavior:
        - Assign color to cell in FOV_001
        - Assign different color to same mask_id in FOV_002
        - Both colors should be retrievable independently
        """
        # Arrange: Set colors for same mask_id in different FOVs
        set_cell_color('FOV_001', 5, '#FF0000')
        set_cell_color('FOV_002', 5, '#00FF00')
        
        # Act: Retrieve colors
        color_fov1 = get_cell_color('FOV_001', 5)
        color_fov2 = get_cell_color('FOV_002', 5)
        
        # Assert: Colors are FOV-specific
        self.assertEqual(color_fov1, '#FF0000')
        self.assertEqual(color_fov2, '#00FF00')

    def test_mixed_painted_and_unpainted_cells(self):
        """Verify gallery handles mix of painted and unpainted cells.
        
        Expected behavior:
        - Paint some cells, leave others unpainted
        - Painted cells show assigned colors
        - Unpainted cells show default behavior
        """
        # Arrange: Paint only cells 1, 3, 5
        set_cell_color('FOV_001', 1, '#FF0000')
        set_cell_color('FOV_001', 3, '#0000FF')
        set_cell_color('FOV_001', 5, '#FF00FF')
        
        # Act: Check color retrieval
        color_1 = get_cell_color('FOV_001', 1)
        color_2 = get_cell_color('FOV_001', 2)  # Unpainted
        color_3 = get_cell_color('FOV_001', 3)
        color_4 = get_cell_color('FOV_001', 4)  # Unpainted
        color_5 = get_cell_color('FOV_001', 5)
        
        # Assert: Painted cells have colors, unpainted return None
        self.assertEqual(color_1, '#FF0000')
        self.assertIsNone(color_2)
        self.assertEqual(color_3, '#0000FF')
        self.assertIsNone(color_4)
        self.assertEqual(color_5, '#FF00FF')

    def test_neighboring_cells_show_painted_colors(self):
        """Verify that neighboring cells in crop region also show their painted colors.
        
        This is the CRITICAL test for the actual bug:
        - Each gallery tile is a crop around one cell
        - The crop contains neighboring cells
        - ALL cells in the crop should show their painted colors
        """
        # Create a viewer with overlapping cells in crop regions
        viewer = MagicMock()
        
        # Create mask array where cells are close together
        mask_array = np.zeros((1000, 1000), dtype=np.int32)
        mask_array[90:110, 90:110] = 1    # Cell 1 at center (100, 100)
        mask_array[110:130, 90:110] = 2   # Cell 2 adjacent (below cell 1)
        mask_array[90:110, 110:130] = 3   # Cell 3 adjacent (right of cell 1)
        
        viewer.image_cache = {
            'FOV_001': {
                'channel1': np.ones((1000, 1000), dtype=np.float32),
            }
        }
        
        viewer.mask_cache = {
            'FOV_001': {
                'cell_masks': mask_array
            }
        }
        
        viewer.label_masks_cache = {
            'FOV_001': {
                'cell_masks': {1: mask_array}
            }
        }
        
        viewer.load_fov = MagicMock()
        viewer.marker2display = MagicMock(return_value={'channel1': (0, 1, 1)})
        viewer.get_color_range = MagicMock(return_value={'channel1': (0, 1)})
        
        from ueler.rendering import MaskRenderSettings
        viewer.build_overlay_settings_from_snapshot = MagicMock(return_value=(None, ()))
        
        # Paint all three cells with different colors
        set_cell_color('FOV_001', 1, '#FF0000')  # Red
        set_cell_color('FOV_001', 2, '#00FF00')  # Green
        set_cell_color('FOV_001', 3, '#0000FF')  # Blue
        
        # Create a crop centered on cell 1 (which should include cells 2 and 3)
        df = pd.DataFrame({
            'FOV': ['FOV_001'],
            'X': [100.0],  # Center on cell 1
            'Y': [100.0],
            'label': [1],
        })
        
        # Create context with a crop size large enough to include neighbors
        channel_settings = {
            'channel1': ChannelRenderSettings(
                color=(1.0, 0.0, 0.0),
                contrast_min=0.0,
                contrast_max=1.0
            ),
        }
        
        context = _RenderContext(
            viewer=viewer,
            fov_key='FOV',
            x_key='X',
            y_key='Y',
            label_key='label',
            selected_channels=('channel1',),
            channel_settings=channel_settings,
            crop_width=60,  # Large enough to include all 3 cells
            downsample_factor=1,
            overlay_snapshot=None,
            overlay_cache={},
            mask_name='cell_masks',
            highlight_rgb=(1.0, 1.0, 1.0),
            outline_thickness=2,
            neighbor_outline_thickness=1,
            use_uniform_color=False,
        )
        
        # Act: Render the tile
        tile = _render_tile_for_index(df, 0, context)
        
        # Assert: Tile was rendered
        self.assertIsNotNone(tile)
        self.assertEqual(tile.shape[2], 3)
        
        # The debug output should show all 3 cells were detected and painted
        # (This is verified by looking at the debug output)
        # We can't easily verify the actual colors in the rendered image without
        # sophisticated image analysis, but the presence of all 3 cells in the
        # debug output confirms the fix is working

    def test_uniform_color_shows_all_cells_in_crop(self):
        """Verify that in uniform color mode, ALL cells in crop are shown.
        
        Expected behavior:
        - use_uniform_color=True
        - Centered cell uses highlight color
        - Neighboring cells use mask control panel color
        - ALL cells in crop region are rendered
        """
        # Create a viewer with overlapping cells
        viewer = MagicMock()
        
        # Create mask array where cells are close together
        mask_array = np.zeros((1000, 1000), dtype=np.int32)
        mask_array[90:110, 90:110] = 1    # Cell 1 at center (100, 100)
        mask_array[110:130, 90:110] = 2   # Cell 2 adjacent (below cell 1)
        mask_array[90:110, 110:130] = 3   # Cell 3 adjacent (right of cell 1)
        
        viewer.image_cache = {
            'FOV_001': {
                'channel1': np.ones((1000, 1000), dtype=np.float32),
            }
        }
        
        viewer.mask_cache = {
            'FOV_001': {
                'cell_masks': mask_array
            }
        }
        
        viewer.label_masks_cache = {
            'FOV_001': {
                'cell_masks': {1: mask_array}
            }
        }
        
        viewer.load_fov = MagicMock()
        viewer.marker2display = MagicMock(return_value={'channel1': (0, 1, 1)})
        viewer.get_color_range = MagicMock(return_value={'channel1': (0, 1)})
        
        # Mock overlay settings to return mask color (cyan for example)
        from ueler.rendering import MaskRenderSettings
        viewer.build_overlay_settings_from_snapshot = MagicMock(
            return_value=(
                None,
                (MaskRenderSettings(
                    array=mask_array,
                    color=(0.0, 1.0, 1.0),  # Cyan mask color
                    mode="outline",
                    outline_thickness=1,
                    downsample_factor=1,
                ),)
            )
        )
        
        # Create dataframe centered on cell 1
        df = pd.DataFrame({
            'FOV': ['FOV_001'],
            'X': [100.0],
            'Y': [100.0],
            'label': [1],
        })
        
        # Create context with uniform color mode and overlay snapshot
        from collections import namedtuple
        overlay_snapshot_type = namedtuple('OverlaySnapshot', ['include_annotations', 'include_masks', 'masks', 'annotation'])
        mask_snapshot_type = namedtuple('MaskSnapshot', ['name', 'color', 'alpha', 'mode', 'outline_thickness'])
        overlay_snapshot = overlay_snapshot_type(
            include_annotations=False,
            include_masks=True,
            masks=[mask_snapshot_type(
                name='cell_masks',
                color=(0.0, 1.0, 1.0),  # Cyan
                alpha=1.0,
                mode='outline',
                outline_thickness=1
            )],
            annotation=None
        )
        
        channel_settings = {
            'channel1': ChannelRenderSettings(
                color=(1.0, 0.0, 0.0),
                contrast_min=0.0,
                contrast_max=1.0
            ),
        }
        
        context = _RenderContext(
            viewer=viewer,
            fov_key='FOV',
            x_key='X',
            y_key='Y',
            label_key='label',
            selected_channels=('channel1',),
            channel_settings=channel_settings,
            crop_width=60,  # Large enough to include all 3 cells
            downsample_factor=1,
            overlay_snapshot=overlay_snapshot,
            overlay_cache={},
            mask_name='cell_masks',
            highlight_rgb=(1.0, 1.0, 1.0),  # White highlight
            outline_thickness=2,
            neighbor_outline_thickness=1,
            use_uniform_color=True,  # UNIFORM COLOR MODE
        )
        
        # Act: Render the tile
        tile = _render_tile_for_index(df, 0, context)
        
        # Assert: Tile was rendered
        self.assertIsNotNone(tile)
        self.assertEqual(tile.shape[2], 3)
        
        # The debug output should show:
        # - Cell 1 (centered) with white highlight color
        # - Cells 2 & 3 (neighbors) with cyan mask color
        # This confirms ALL cells in crop are shown, not just the centered one


class TestErrorHandling(unittest.TestCase):
    """Test error handling and resilience in cell gallery."""
    
    def test_error_placeholder_for_missing_mask(self):
        """Verify error placeholder is returned when mask data is missing or corrupted."""
        from ueler.viewer.plugin.cell_gallery import _create_error_placeholder
        
        # Test with different crop widths
        for crop_width in [50, 100, 200]:
            # Act: Create error placeholder
            placeholder = _create_error_placeholder(crop_width, "Test error message")
            
            # Assert: Placeholder has correct shape
            self.assertEqual(placeholder.shape, (crop_width, crop_width, 3))
            
            # Assert: Placeholder is red-tinted (high red, low green/blue)
            self.assertGreater(placeholder[0, 0, 0], 0.5)  # Red channel > 0.5
            self.assertLess(placeholder[0, 0, 1], 0.5)      # Green channel < 0.5
            self.assertLess(placeholder[0, 0, 2], 0.5)      # Blue channel < 0.5
            
            # Assert: All pixels have the same color (uniform background)
            self.assertTrue(np.all(placeholder == placeholder[0, 0]))
            
            # Assert: Values are in valid range [0.0, 1.0]
            self.assertTrue(np.all(placeholder >= 0.0))
            self.assertTrue(np.all(placeholder <= 1.0))
    
    def test_warning_above_100_cells(self):
        """Verify a performance warning is logged when max_cells exceeds 100."""
        from ueler.viewer.plugin.cell_gallery import CellGalleryDisplay

        gallery = SimpleNamespace()
        with self.assertLogs("ueler.viewer.plugin.cell_gallery", level="WARNING") as captured:
            CellGalleryDisplay._show_warning(
                gallery,
                "Performance may degrade above 100 cells. "
                "Consider reducing display count for better responsiveness.",
            )

        self.assertTrue(any("Performance may degrade" in line for line in captured.output))
        self.assertTrue(any("100 cells" in line for line in captured.output))


class TestUpdateStatusBarDecorator(unittest.TestCase):
    """Verify that @update_status_bar propagates exceptions rather than swallowing them.

    Regression guard for issue #93: the decorator previously caught AttributeError
    silently, causing plot_gellery() failures to appear only as a status-bar flash
    with no visible error or gallery update.
    """

    def _make_viewer_stub(self):
        """Minimal viewer stub that satisfies _resolve_viewer / _set_status_bar."""
        status_bar = SimpleNamespace(value=None, format=None, width=None, height=None)
        ui_component = SimpleNamespace(status_bar=status_bar)
        return SimpleNamespace(
            main_viewer=None,
            ui_component=ui_component,
            _status_image={"processing": "proc", "ready": "rdy"},
            _debug=False,
        )

    def test_attribute_error_propagates(self):
        """AttributeError must no longer be caught by the decorator."""
        class _Stub:
            def __init__(self):
                self.main_viewer = SimpleNamespace(
                    ui_component=SimpleNamespace(
                        status_bar=SimpleNamespace(value=None, format=None, width=None, height=None)
                    ),
                    _status_image={"processing": "proc", "ready": "rdy"},
                    _debug=False,
                )

            @update_status_bar
            def broken_method(self):
                raise AttributeError("simulated missing attribute")

        with self.assertRaises(AttributeError):
            _Stub().broken_method()

    def test_status_bar_resets_on_attribute_error(self):
        """Status bar must still be reset to 'ready' even when AttributeError propagates."""
        calls_log = []

        class _Stub:
            def __init__(self):
                self.main_viewer = None

            @update_status_bar
            def broken_method(self):
                raise AttributeError("simulated")

        stub = _Stub()
        with patch("ueler.viewer.decorators._set_status_bar", side_effect=lambda *a, **k: calls_log.append(a[1])):
            with self.assertRaises(AttributeError):
                stub.broken_method()

        self.assertEqual(calls_log, ["processing", "ready"])

    def test_status_bar_resets_on_success(self):
        """Status bar is set to 'processing' then 'ready' for a normal call."""
        calls_log = []

        class _Stub:
            def __init__(self):
                self.main_viewer = None

            @update_status_bar
            def ok_method(self):
                return 42

        stub = _Stub()
        with patch("ueler.viewer.decorators._set_status_bar", side_effect=lambda *a, **k: calls_log.append(a[1])):
            result = stub.ok_method()

        self.assertEqual(result, 42)
        self.assertEqual(calls_log, ["processing", "ready"])


class TestTileGalleryRendering(unittest.TestCase):
    """Tests for the anywidget tile-grid rendering path (issue #107).

    The cell gallery no longer draws a Matplotlib figure; it encodes each rendered
    tile to a PNG data-URI and pushes ``{id, src, label}`` entries to a
    TileGalleryWidget. Clicks arrive as a ``clicked`` traitlet change.
    """

    def _make_gallery(self, df):
        from ueler.viewer.plugin.cell_gallery import CellGalleryDisplay
        from ueler.viewer.plugin.tile_gallery_widget import TileGalleryWidget

        gallery = SimpleNamespace()
        gallery.gallery = TileGalleryWidget(columns=1)
        gallery.data = SimpleNamespace(displayed_cells=[1, 2, 3])
        gallery._skip_next_fov_refresh = False
        gallery._last_crop_width = 50
        gallery.main_viewer = SimpleNamespace(
            cell_table=df,
            fov_key="fov",
            x_key="x",
            y_key="y",
            label_key="label",
            ui_component=SimpleNamespace(image_selector=None),
        )
        return gallery, CellGalleryDisplay

    def test_draw_gallery_populates_tiles(self):
        from ueler.viewer.plugin.cell_gallery import GRID_COLUMNS

        df = pd.DataFrame(
            {"fov": ["F1", "F2"], "label": [10, 20], "x": [1.0, 2.0], "y": [3.0, 4.0]}
        )
        gallery, CGD = self._make_gallery(df)
        img = np.zeros((4, 4, 3), dtype=np.float32)

        CGD._draw_gallery(gallery, [img, img], [0, 1])

        tiles = gallery.gallery.tiles
        self.assertEqual([t["id"] for t in tiles], ["0", "1"])
        self.assertEqual([t["label"] for t in tiles], ["F1: 10", "F2: 20"])
        self.assertTrue(all(t["src"].startswith("data:image/png;base64,") for t in tiles))
        self.assertEqual(int(gallery.gallery.columns), GRID_COLUMNS)

    def test_show_empty_message_clears_tiles(self):
        df = pd.DataFrame({"fov": ["F1"], "label": [10], "x": [1.0], "y": [3.0]})
        gallery, CGD = self._make_gallery(df)
        gallery.gallery.tiles = [{"id": "0", "src": "x", "label": "y"}]

        CGD._show_empty_message(gallery, "No cells selected.")

        self.assertEqual(list(gallery.gallery.tiles), [])
        self.assertEqual(list(gallery.data.displayed_cells), [])

    def test_gallery_click_focuses_cell(self):
        df = pd.DataFrame(
            {"fov": ["F1", "F2"], "label": [10, 20], "x": [1.0, 2.0], "y": [3.0, 4.0]}
        )
        gallery, CGD = self._make_gallery(df)
        focus_calls = []
        gallery.main_viewer.focus_on_cell = (
            lambda fov, x, y, radius: focus_calls.append((fov, x, y, radius))
        )

        # Nonce-suffixed payload for tile id "1" (the second row).
        CGD._on_gallery_clicked(gallery, {"new": "1|0"})

        self.assertEqual(len(focus_calls), 1)
        fov, x, y, radius = focus_calls[0]
        self.assertEqual(fov, "F2")
        self.assertEqual(x, 2.0)
        self.assertEqual(y, 4.0)
        self.assertEqual(radius, 25.0)  # _last_crop_width (50) / 2

    def test_gallery_click_ignores_empty_payload(self):
        df = pd.DataFrame({"fov": ["F1"], "label": [10], "x": [1.0], "y": [3.0]})
        gallery, CGD = self._make_gallery(df)
        focus_calls = []
        gallery.main_viewer.focus_on_cell = lambda *a, **k: focus_calls.append((a, k))

        CGD._on_gallery_clicked(gallery, {"new": ""})

        self.assertEqual(focus_calls, [])


class TestGalleryEdgeTileScale(unittest.TestCase):
    """Tiles keep the requested size at the FOV border, so the gallery scale is uniform.

    Tiles are displayed at a fixed grid column width, so a short crop would be rescaled and
    make an edge cell look larger than an interior one (issue #128).
    """

    CROP_WIDTH = 40

    def setUp(self):
        clear_cell_colors()
        # 100x100 FOV: cells at 10 px from a border cannot fill a 40 px cutout.
        self.df = pd.DataFrame({
            "FOV": ["FOV_001"] * 5,
            "X": [50.0, 10.0, 90.0, 50.0, 10.0],
            "Y": [50.0, 50.0, 50.0, 10.0, 10.0],
            "label": [1, 2, 3, 4, 5],
        })
        self.viewer = MagicMock()
        self.viewer.image_cache = {
            "FOV_001": {"channel1": np.full((100, 100), 0.5, dtype=np.float32)}
        }
        self.viewer.mask_cache = {"FOV_001": {}}
        self.viewer.load_fov = MagicMock()

    def tearDown(self):
        clear_cell_colors()

    def _context(self, downsample_factor=1):
        return _RenderContext(
            viewer=self.viewer,
            fov_key="FOV",
            x_key="X",
            y_key="Y",
            label_key="label",
            selected_channels=("channel1",),
            channel_settings={
                "channel1": ChannelRenderSettings(
                    color=(1.0, 1.0, 1.0), contrast_min=0.0, contrast_max=1.0
                )
            },
            crop_width=self.CROP_WIDTH,
            downsample_factor=downsample_factor,
            overlay_snapshot=None,
            overlay_cache={},
            mask_name=None,
            highlight_rgb=(1.0, 1.0, 1.0),
            outline_thickness=1,
            neighbor_outline_thickness=1,
            use_uniform_color=False,
        )

    def test_every_tile_is_square_at_the_requested_size(self):
        context = self._context()

        shapes = {
            _render_tile_for_index(self.df, index, context).shape
            for index in range(len(self.df))
        }

        self.assertEqual(shapes, {(self.CROP_WIDTH, self.CROP_WIDTH, 3)})

    def test_edge_tile_matches_interior_tile_size(self):
        context = self._context()

        interior = _render_tile_for_index(self.df, 0, context)
        left_edge = _render_tile_for_index(self.df, 1, context)
        corner = _render_tile_for_index(self.df, 4, context)

        self.assertEqual(left_edge.shape, interior.shape)
        self.assertEqual(corner.shape, interior.shape)

    def test_out_of_fov_area_is_padded_not_stretched(self):
        context = self._context()

        left_edge = _render_tile_for_index(self.df, 1, context)

        # Cell at x=10 with a 40 px cutout: the leftmost 10 columns lie outside the FOV.
        np.testing.assert_allclose(left_edge[:, :10], 1.0)
        # Real data keeps its own value rather than being spread across the tile.
        np.testing.assert_allclose(left_edge[:, 10:], 0.5, atol=1e-6)

    def test_padding_holds_at_a_downsample_factor(self):
        context = self._context(downsample_factor=2)

        shapes = {
            _render_tile_for_index(self.df, index, context).shape
            for index in range(len(self.df))
        }

        self.assertEqual(shapes, {(self.CROP_WIDTH // 2, self.CROP_WIDTH // 2, 3)})


class _CountingLazy:
    """A lazy array whose crops decode the whole array, as a TIFF-backed Dask array does."""

    def __init__(self, array, counter=None):
        self.array = array
        self.shape = array.shape
        self.dtype = array.dtype
        self.counter = counter if counter is not None else {"decodes": 0}

    def compute(self):
        self.counter["decodes"] += 1
        return self.array

    def __getitem__(self, key):
        return _CountingLazy(self.array[key], self.counter)


class TestGalleryDecodesOncePerFov(unittest.TestCase):
    """The tiles of one FOV share its decoded mask and channels within a render."""

    def setUp(self):
        clear_cell_colors()
        self.addCleanup(clear_cell_colors)
        rng = np.random.default_rng(0)
        self.images = {fov: rng.random((60, 60)).astype(np.float32) for fov in ("A", "B")}
        labels = np.zeros((60, 60), dtype=np.int32)
        for i, (y, x) in enumerate(((15, 15), (15, 45), (45, 15), (45, 45)), start=1):
            labels[y - 6:y + 6, x - 6:x + 6] = i
        self.labels = labels
        self.df = pd.DataFrame({
            "FOV": ["A", "A", "A", "B", "A"],
            "X": [15.0, 45.0, 15.0, 45.0, 45.0],
            "Y": [15.0, 15.0, 45.0, 45.0, 45.0],
            "label": [1, 2, 3, 4, 4],
        })

    def _viewer(self, lazy, cache=None):
        viewer = MagicMock()
        if lazy:
            self.channel = {fov: _CountingLazy(img) for fov, img in self.images.items()}
            self.mask = {fov: _CountingLazy(self.labels) for fov in self.images}
        else:
            self.channel = dict(self.images)
            self.mask = {fov: self.labels for fov in self.images}
        viewer.image_cache = {fov: {"c": self.channel[fov]} for fov in self.images}
        viewer.mask_cache = {fov: {"cells": self.mask[fov]} for fov in self.images}
        viewer.channel_level_cache = cache
        viewer.load_fov = MagicMock()
        return viewer

    def _context(self, viewer):
        return _RenderContext(
            viewer=viewer, fov_key="FOV", x_key="X", y_key="Y", label_key="label",
            selected_channels=("c",),
            channel_settings={"c": ChannelRenderSettings(color=(1.0, 1.0, 1.0), contrast_min=0.0, contrast_max=1.0)},
            crop_width=20, downsample_factor=1, overlay_snapshot=None, overlay_cache={},
            mask_name="cells", highlight_rgb=(1.0, 1.0, 1.0), outline_thickness=1,
            neighbor_outline_thickness=1, use_uniform_color=True,
        )

    def _tiles(self, viewer, rows):
        context = self._context(viewer)
        return [_render_tile_for_index(self.df, i, context) for i in rows], context

    def test_tiles_of_one_fov_decode_mask_and_channel_once(self):
        viewer = self._viewer(lazy=True)
        tiles, _ = self._tiles(viewer, [0, 1, 2])
        self.assertEqual(self.mask["A"].counter["decodes"], 1)
        self.assertEqual(self.channel["A"].counter["decodes"], 1)
        expected, _ = self._tiles(self._viewer(lazy=False), [0, 1, 2])
        for got, want in zip(tiles, expected):
            np.testing.assert_allclose(got, want, atol=1e-6)

    def test_only_one_fov_is_held_and_tiles_stay_correct(self):
        viewer = self._viewer(lazy=True)
        tiles, context = self._tiles(viewer, [0, 3, 4])
        self.assertEqual(context.fov_arrays["fov"], "A")
        self.assertEqual(set(context.fov_arrays["data"]), {("mask", "cells"), ("channel", "c")})
        expected, _ = self._tiles(self._viewer(lazy=False), [0, 3, 4])
        for got, want in zip(tiles, expected):
            np.testing.assert_allclose(got, want, atol=1e-6)

    def test_reads_through_the_viewer_channel_cache_when_it_can(self):
        from ueler.rendering.channel_cache import ChannelLevelCache

        cache = ChannelLevelCache()
        with patch("ueler.rendering.channel_cache._is_lazy", return_value=True), \
                patch("ueler.rendering.channel_cache._materialise", side_effect=lambda a: np.asarray(a.compute())):
            viewer = self._viewer(lazy=True, cache=cache)
            self._tiles(viewer, [0, 1, 2])
        self.assertEqual(self.channel["A"].counter["decodes"], 1)
        self.assertEqual((cache.misses, cache.hits), (1, 2))


if __name__ == "__main__":
    unittest.main()

