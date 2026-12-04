
# Arabidopsis segmentation and quantification

This pipeline takes top-view images of trays with N Arabidopsis plants, and determines per plant:
the area, the green and yellow area, and bacterial luminescence spot statistics.

It uses two steps:
- **Phase 3, segmentation**: a trained neural network (U-Net) finds the plants in the RGB images.
- **Phase 4, postprocessing**: measures each plant, and makes tables and plots.

(Phases 1 and 2 are only needed to retrain the network, see [Advanced](#advanced).)

## Installation

You only need to do this once.

**1. Install conda**, if you don't have it yet
(see [these instructions](https://www.biodsc.nl/posts/installing_conda_python.html#how-to-install-conda)).

**2. Download this repository**: click the green "<> Code" button on GitHub, choose "Download ZIP" and unzip it.
Or use git:

```bash
git clone https://github.com/Jintram/2026_MLeafs_arabidopsis-fromtop-ML.git
```

**3. Install the required software.** Open a terminal, go to the folder of this repository, and create the
conda environment (this can take a few minutes):

```bash
cd /path/to/2026_MLeafs_arabidopsis-fromtop-ML
conda env create -f environment.yml
```

*Technical note: This environment.yml also contains a link to the custom-written
[cheeky_cells](https://github.com/Jintram/Cheeky-cells) repository, which will be installed automatically (version is locked).*

**4. Download the trained network** from [SURFdrive](https://surfdrive.surf.nl/s/x2WJs69xiTKZkiX)
(`modelUNet20260524_2309__trained12h04m.pth`, 124 MB), and put the file in the folder `models/` of this repository.

## Run the example

The folder `example_input/` holds images of two trays. In the terminal, go to the folder of this repository
and activate the environment:

```bash
cd /path/to/2026_MLeafs_arabidopsis-fromtop-ML
conda activate ara-fromtop
```

**1. Segment the images (phase 3):**

```bash
python cli_phase3_segmentation.py example_input example_output
```

This works as is on a Mac with Apple Silicon. On other computers, add one of these to the command:
- With an NVIDIA graphics card: `--target_device cuda`
- Without one (slower, 1-2 minutes per image): `--target_device cpu --tile_size 1024 --batch_size 1`

If the script stops because it runs out of memory, also add `--tile_size 1024 --batch_size 1`.
This processes the image in parts, and gives practically the same result.

**2. Measure the plants (phase 4):**

```bash
python cli_phase4_postprocessing.py example_input example_output --save_plant_pdfs True
```

With `--save_plant_pdfs True`, you also get a plot of each plant. Leave it out if you don't need these.

**3. Look at the results** in `example_output/`:

| File or folder | Contents |
|---|---|
| `postprocessed/results_plants.csv` | measurements, one row per plant |
| `postprocessed/results_images.csv` | summary, one row per image, including any errors |
| `postprocessed/*_overview.pdf` | plot per image: check here whether the plants were found correctly |
| `postprocessed/per_plant/` | plots per plant (`A1.pdf` to `D4.pdf`), in one folder per image |
| `plots/` | plots of the segmentation (phase 3) |

To see what the results should look like, see [examples_output_frozenlowres/](examples_output_frozenlowres/). Its plots
have a low resolution to save space; yours will be sharper.

## Run it on your own images

Use the same two commands, with your own input and output folder. Use the same two folders for both phases.

- Put the RGB and luminescence images together in the input folder. Their names should be the same, except for
  `TopRGB` and `TopES`. Use names like those in `example_input/`, because the sample information is read from them.
- Images without a luminescence image are also processed, but without the luminescence measurements.
- The images should be taken with the same camera setup as the example, because the positions of the plants in the
  tray and the alignment of the two cameras are fixed (see `calibration_data/`).
- Existing results in the output folder are overwritten.
- You can run the scripts from any folder by giving their full path, e.g.
  `python /path/to/2026_MLeafs_arabidopsis-fromtop-ML/cli_phase3_segmentation.py my_images my_output`.

## Change the settings

Add `--<name> <value>` to a command to change a setting, like `--save_plant_pdfs True` above. You can add more than
one. For example, to also change which hues count as yellow:

```bash
python cli_phase4_postprocessing.py example_input example_output --save_plant_pdfs True --yellow_hue_range "(0, 60)"
```

You can find all settings, with their default values, here:
- **Phase 4**: `Phase4Config`, at the top of [arafromtop/postprocessing.py](arafromtop/postprocessing.py).
- **Phase 3**: `Phase3Config`, in [Cheeky-cells](https://github.com/Jintram/Cheeky-cells/blob/main/cheeky_cells/orchestrators/orchestrate_phase3_clean.py).
  You normally don't need to change these, except to use another network: `--model_checkpoint_to_load models/<name>.pth`.

The settings used for phase 4 are saved in `postprocessed/config_used.json`.

## Advanced

- **Run from Python**: `pipelineclean_phase3_example_arabtop.py` and `pipelineclean_phase4_postprocessing.py` are
  versions to run interactively (e.g. in VS Code). Adjust the paths in these files first.
- **Retrain the network**: annotate images with `pipelineclean_phase1_example_arabtop.py` (phase 1), and train with
  `pipelineclean_phase2_example_arabtop.py` (phase 2). These scripts still need to be updated to the current version
  of [Cheeky-cells](https://github.com/Jintram/Cheeky-cells), which also explains both phases.
- **Use existing annotations in tif format**: convert them with `dev/helpers/convert_tifs_to_npy.py`, and make sure
  that the filename is `<original-name>_tile_seg.npy`.

## To do

- **Training data**: organize the annotated images.
- **Network**: train again, with a better learning rate schedule (as in the [root length](https://github.com/Jintram/2025_Root-length) project). Journal the training process.
- **Model file**: put it online in a more appropriate database than SURFdrive.


## LLM attribution

Parts of this repository were written with the assistance of a large language model (Claude Opus 5.5, Anthropic), used
for writing, editing and refactoring code, and for documentation. General guidelines given to Claude are in
[claude.md](claude.md).

The analysis was designed by the authors. Claude was used to expand it into a pipeline, of which the code was thoroughly
reviewed and/or edited by the authors. Exceptions are the code for the camera calibration, the plots and the command
line scripts: these were largely written by Claude, and have currently been checked less extensively.