
"""Phase 4 from the command line: postprocess the segmentations from phase 3.

Usage:
    python cli_phase4_postprocessing.py <dir_input> <dir_output> [--<param name> <value> ...]

Use the same directories as for phase 3: <dir_input> holds the images (TopRGB and TopES),
<dir_output>/segfiles/ the segmentations. Results are saved in <dir_output>/postprocessed/.
Optional parameters are the fields of Phase4Config (arafromtop/postprocessing.py), e.g.
    --save_plant_pdfs True --min_value 30 --yellow_hue_range "(0, 60)"

Code based on pipelineclean_phase4_postprocessing.py, adapted by Claude Opus 5.5 (Anthropic).
"""

# %% ###########################################################################
# Libraries

import os
import sys

import arafromtop.cli_helpers as ara_cli
import arafromtop.postprocessing as p4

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
    config4 = p4.Phase4Config(
        dir_seg = os.path.join(dir_output, "segfiles/"),
        dir_rgb = dir_input,
        dir_lum = dir_input,
        dir_output = os.path.join(dir_output, "postprocessed/")
        # see Phase4Config for all other parameters (thresholds, plot options)
    )

    # Apply optional command line parameters
    config4 = ara_cli.set_config_params(config4, sys.argv[3:])

    # Process the directory
    plants_df, images_df = p4.process_directory(config4)

    # Print some results (columns that are missing, e.g. without ES images, are skipped)
    print(images_df.filter(items=["image", "status", "n_plants", "lum_available", "n_spots_total",
                                  "n_spots_unassigned", "warning_oversized_spot"]))
