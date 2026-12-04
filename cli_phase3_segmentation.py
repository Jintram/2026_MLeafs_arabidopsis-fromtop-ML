
"""Phase 3 from the command line: segment all RGB images in a directory.

Usage:
    python cli_phase3_segmentation.py <dir_input> <dir_output> [--<param name> <value> ...]

<dir_input> holds the images (TopRGB; other files, such as TopES, are skipped).
The segmentations are saved in <dir_output>/segfiles/, plots in <dir_output>/plots/.
Optional parameters are the fields of Phase3Config (cheeky_cells), e.g.
    --model_checkpoint_to_load /path/to/model.pth --target_device cpu --DPI_plots 300

Code based on pipelineclean_phase3_example_arabtop.py, adapted by Claude Opus 5.5 (Anthropic).
"""

# %% ###########################################################################
# Libraries

import sys

from matplotlib.colors import ListedColormap

import cheeky_cells.orchestrators.orchestrate_phase3_clean as o3
import cheeky_cells.plotting.plotting as pp

import arafromtop.cli_helpers as ara_cli

# %% ###########################################################################
# Configuration

# Model used, unless --model_checkpoint_to_load is given
CURRENT_MODEL = '/Users/m.wehrens/Data_UVA/2026_02_araplants_highthroughput/TRAINING/TRAINING_2layers/models/modelUNet20260524_2309__trained12h04m.pth'

# Colormap for display of annotation
custom_colormap_mpl = ListedColormap([
        '#000000',
        '#E9BF94',
        '#FFFFFF' # 'darkgreen', # changed to white for visibily
    ])

# %% ###########################################################################
# Run from the command line

if __name__ == "__main__":

    # Show usage if the directories are missing
    if len(sys.argv) < 3:
        sys.exit(__doc__)

    # Input and output directory
    dir_input, dir_output = sys.argv[1:3]
        # dir_input, dir_output = "example_input/", "example_output/"  # debug

    # Set up the configuration
    config3 = o3.Phase3Config(
        segmentation_dir = dir_output,
        nr_classes = 3,
        nr_channels_input = 3, # (input is rgb, so 3 channels)
        model_checkpoint_to_load = CURRENT_MODEL,
        bg_percentile = 10,
        data_path_input = dir_input,
        cmap_custom = custom_colormap_mpl,
        fn_plotting = pp.plot_overlay_n_pred,
        DPI_plots = 1200,
        extraplottingparams = {'mylinewidths':.01}
    )

    # Apply optional command line parameters
    config3 = ara_cli.set_config_params(config3, sys.argv[3:])

    # Collect the files to segment, RGB images only
    config3 = o3.collect_filelist(config3)
    is_rgb = config3.df_metadata["filename"].str.contains("TopRGB")
    config3.df_metadata = config3.df_metadata[is_rgb].reset_index(drop=True)

    # Now segment them
    pp.set_global_fontsize(8)
    o3.segment_all_files(config3, overwrite_files=True)
