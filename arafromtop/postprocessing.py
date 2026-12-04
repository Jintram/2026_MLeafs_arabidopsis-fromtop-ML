
"""Phase-4 postprocessing: plant ROIs, colour split and luminescence per plant.

Call `process_directory(config4)` from a runner script; see
`pipelineclean_phase4_postprocessing.py`.
"""

################################################################################
# %% Libraries

import glob
import json
import os
import re
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt

import imageio.v3 as iio
import numpy as np
import pandas as pd

import skimage as sk

import arafromtop.calibration as ara_cal
import arafromtop.color_classification as ara_col # import importlib; importlib.reload(ara_col)
import arafromtop.luminescence as ara_lum
import arafromtop.plant_rois as ara_plant
import arafromtop.plotting as ara_plot

REPO_ROOT = Path(__file__).resolve().parents[1]

################################################################################
# %% Configuration


@dataclass
class Phase4Config:
    # Input and output directories
    dir_seg: str
    dir_rgb: str
    dir_lum: str
    dir_output: str
    glob_pattern: str = "**/*_seg.npz"

    # Files in the repo (relative paths are resolved against the repo root)
    seed_mask_path: str = "calibration_data/seedmask_positions.png"
    position_names_path: str = "calibration_data/seedmask_positions.csv"  # seed label -> name (A1)
    transform_path: str = "calibration_data/tf_lum_to_rgb.npy"
    calib_lum_path: str = "calibration_data/Calibration16tray§004_TopESLive_2023-10-02T12-44-33.png"
    calib_rgb_path: str = "calibration_data/Calibration16tray§004_TopRGB_2023-10-02T12-44-33.png"

    # Plant ROIs 
    plant_classlabel: int = 2 # segmentation label that is plant
    dilation_radius: int = 10 # radius used to connect plants
    min_size_cluster: int = 600 # XXX
    min_size_wholeplant: int = 400 # XXX

    # Colour classification (HSV cutoffs, see ara_col.classify_hsv)
    yellow_hue_range: tuple = (0, 72)  # hue (deg) counted as yellow, [low, high); old: (52, 72)
    green_hue_range: tuple = (72, 142)  # hue (deg) counted as green, [low, high)
    yellow_min_saturation: float = 0.20  # minimal saturation (0-1) for yellow; old: 0.33
    green_min_saturation: float = 0.33  # minimal saturation (0-1) for green
    min_value: int = 25  # minimal brightness, max(R, G, B) (0-255); old: 25
    morph_size: int = 3  # side of the square to open/close the yellow mask (0 = off)

    # Luminescence: cutoff = mode + max(n_sigma*sigma_below, n_sigma*min_sigma_frac*mode),
    # from the raw ES image; spots are detected in the ES image warped to the RGB frame
    n_sigma: float = 5  # cutoff distance from the background, in sigma
    min_sigma_frac: float = 0.1  # minimal sigma, as fraction of the background
    min_spot_size: int = 1  # smaller spots are removed (RGB px; 1 ES px = ~1.75 RGB px)
    max_spot_size: int = 1750  # larger spots are flagged (RGB px; was 1000 ES px)
    exclude_oversized: bool = False  # also remove the oversized spots
    assign_radius: int = 15  # plant ROI expansion for spot assignment (RGB px)

    # Output
    gamma: float = 0.5
    save_npz: bool = True
    save_overview_pdf: bool = True
    save_plant_pdfs: bool = False
    resolution_overview: int = 1200  # of the overview PDF (dots per inch)
    resolution_plant: int = 300  # of the per-plant PDFs (dots per inch)

    def resolve(self, path):
        """Resolve a path relative to the repo root (absolute paths are kept)."""
        path_resolved = str(path if os.path.isabs(path) else REPO_ROOT / path)
        return path_resolved

    def color_params(self):
        keys = ["yellow_hue_range", "green_hue_range", "yellow_min_saturation",
                "green_min_saturation", "min_value", "morph_size"]
        params = {k: getattr(self, k) for k in keys}
        return params

################################################################################
# %% Files and names


def parse_sample_name(image_name):
    """Parse parts of filename as metadata"""

    # Remove the "XX_DPI_" prefix, and the space that's sometimes in "14 dpi"
    name_short = re.sub(r"^\d+_DPI_", "", image_name).replace(" dpi", "dpi")

    # Split into the fields (meaning of C and s unknown, see issue list)
    C, tray, dpi, s, remainder = re.split("[ §_]", name_short, maxsplit=4)

    # Get the timestamp
    timestamp = re.search(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}", remainder).group()

    sample_info = {"C": C,
                   "tray": tray,
                   "dpi": dpi,
                   "s": s,
                   "timestamp": timestamp}
    
    return sample_info


def find_lum_file(rgb_filename, dir_lum):
    """Return the path of the ES image matching an RGB image (TopRGB -> TopES), or None."""

    # Search/replace to get corresponding ES file
    lum_name = os.path.basename(rgb_filename).replace("TopRGB", "TopES")

    # If direct corresponding file exists, use it
    direct = os.path.join(dir_lum, lum_name)
    if os.path.exists(direct):
        return direct
    
    # otherwise look for it    
    hits = glob.glob(os.path.join(glob.escape(dir_lum), "**", glob.escape(lum_name)), recursive=True)

    # if >1 hits, throw warning
    if len(hits) > 1:
        print(f"Warning: multiple ES files found (using 1st hit) for {rgb_filename}: {hits}")
    
    return hits[0] if hits else None


def get_transform(config4):
    """Load the ES->RGB transform; fit and save it from the calibration images if missing."""

    # The result (matrix_lum_to_rgb elsewhere) is a skimage ProjectiveTransform: the
    # 3x3 matrix (.params) plus methods such as .inverse
    
    path_matrix_tf = config4.resolve(config4.transform_path)
    
    # Fit, save, and save a visual check next to it (only if not saved before)
    if not os.path.exists(path_matrix_tf):
        img_lum = iio.imread(config4.resolve(config4.calib_lum_path))
        img_rgb = iio.imread(config4.resolve(config4.calib_rgb_path))
        matrix_lum_to_rgb, summary = ara_cal.fit_lum_to_rgb(img_lum, img_rgb)
        print(f"Calibration residuals (RGB px): {summary['residuals_rgb_px']}")
        ara_cal.save_transform(matrix_lum_to_rgb, summary, path_matrix_tf)
        ara_cal.plot_calibration_check(img_lum, img_rgb, matrix_lum_to_rgb, summary,
                                       path_matrix_tf.replace(".npy", "_check.pdf"))

    # Load from file (also after fitting, so both cases give the same object)
    matrix_lum_to_rgb = ara_cal.load_transform(path_matrix_tf)
    return matrix_lum_to_rgb

################################################################################
# %% Per-plant table


def measure_plants(image_name, labelmask, labelmask_expanded, position_names, mask_green,
                   mask_yellow, lum_data):
    """One row per tray position (also empty ones), with area, colour and luminescence stats."""

    # Get metadata from filename
    meta = parse_sample_name(image_name)

    # Get plant regionprops
    props = {p.label: p for p in sk.measure.regionprops(labelmask)}
        
    # per-plant green and yellow total area
    n_lbl = max(position_names) + 1
    perplant_green_px = np.bincount(labelmask[mask_green], minlength=n_lbl)
    perplant_yellow_px = np.bincount(labelmask[mask_yellow], minlength=n_lbl)

    # Now go over the plants
    rows = []
    for lbl_plant, position in position_names.items():
        # lbl_plant, position = 1, position_names[1]  # debug
        
        # Plant area properties (eg plant, yellow, green, position)
        prop = props.get(lbl_plant)
        plant_area_px = int(prop.area) if prop else 0
        unclassified_area_px = plant_area_px - int(perplant_green_px[lbl_plant]) - int(perplant_yellow_px[lbl_plant])
        yellow_pct = 100 * perplant_yellow_px[lbl_plant] / plant_area_px if plant_area_px else np.nan
        row = {"image": image_name, **meta, "position": position, "label": lbl_plant,
               "plant_present": prop is not None, 
               "plant_area_px": plant_area_px,
               "green_area_px": int(perplant_green_px[lbl_plant]), 
               "yellow_area_px": int(perplant_yellow_px[lbl_plant]),
               "unclassified_area_px": unclassified_area_px,
               "yellow_pct": yellow_pct,
               "centroid_x": prop.centroid[1] if prop else np.nan,
               "centroid_y": prop.centroid[0] if prop else np.nan}

        # If lum data is available ..
        if lum_data is not None and prop is not None:
            
            # .. calculate luminescence stats per plant
            plant_lum_stats = \
                ara_lum.measure_plant_lum(
                    lum_data, labelmask_expanded, lbl_plant, plant_area_px
                )            
            # And add to current data row
            row.update(plant_lum_stats)

        # Append current data to the list of plants            
        rows.append(row)

    # Compile dataframe
    plants_df = pd.DataFrame(rows)
    
    return plants_df

################################################################################
# %% Single file


def process_single_file(relpath_segfile, config4, seedmask_positions, position_names,
                        matrix_lum_to_rgb):
    """Process one segmentation file; return (plants_df, row_image_summary)."""

    # Get relevant relative and absolute paths
    rel_rgb = relpath_segfile.replace("_seg.npz", ".png")
    image_name = os.path.basename(rel_rgb)
    path_rgb = os.path.join(config4.dir_rgb, rel_rgb)
    path_lum = find_lum_file(image_name, config4.dir_lum)
    out_base = os.path.join(config4.dir_output, re.sub(r"\.png$", "", rel_rgb))

    # Make output dir
    os.makedirs(os.path.dirname(out_base), exist_ok=True)

    # Load segmentation mask and rgb image
    segmask = np.load(os.path.join(config4.dir_seg, relpath_segfile))["img_pred_lbls"]
    img_rgb = iio.imread(path_rgb)[..., :3]
    img_bright = (np.power(img_rgb / 255.0, config4.gamma) * 255).astype(np.uint8)
    # plt.imshow(img_bright)

    # Plant ROIs and colour classification
    labelmask = ara_plant.segmentation_to_plant_rois(
        segmask, seedmask_positions, 
        plant_classlabel = config4.plant_classlabel, 
        dilation_radius=config4.dilation_radius,
        min_size_cluster=config4.min_size_cluster, 
        min_size_wholeplant=config4.min_size_wholeplant)
        # plt.imshow(labelmask)

    # Expand plant ROIs by assign_radius px, to absorb ES/RGB misalignment when assigning
    # spots; gaps between neighbouring plants are split by nearest edge (no overlap)
    labelmask_expanded = sk.segmentation.expand_labels(
        labelmask, distance=config4.assign_radius)
        # plt.imshow(labelmask_expanded)

    # Apply cutoffs to get green and yellow plant area masks
    mask_green, mask_yellow = ara_col.classify_hsv(img_rgb, labelmask > 0, config4)
        # plt.imshow(img_bright); plt.contour(mask_green)
        # plt.imshow(img_rgb); plt.contour(mask_yellow, colors='white')

    # Luminescence (if an ES image is available)    
    if path_lum is not None:
        # Align the ES image and detect spots, then get the image-level statistics
        lum_data = ara_lum.process_luminescence(
            path_lum, labelmask_expanded, matrix_lum_to_rgb, config4)
        image_lum_stats = ara_lum.measure_image_lum(lum_data)
        img_lum_aligned_bgcorr = lum_data["img_lum_aligned_bgcorr"]
    else:
        lum_data, img_lum_aligned_bgcorr = None, None
        image_lum_stats = {"lum_available": False}
        
    # Compile per-plant information
    plants_df = measure_plants(
        image_name, labelmask, labelmask_expanded, position_names,
        mask_green, mask_yellow, lum_data
        )
    
    # Compile whole-image related information
    row_image_summary = {
        "image": image_name,
        **parse_sample_name(image_name),
        "path_rgb": path_rgb,
        "path_lum": path_lum,
        "n_plants": int(plants_df["plant_present"].sum()),
        **image_lum_stats,
        "status": "ok",
        "error": "",
    }

    # Save masks (all in the RGB frame)
    if config4.save_npz:
        
        # Only if available: luminescence spot labels
        selected_lum_data = (
            {"spot_lbl": lum_data["spot_lbl"]}
            if lum_data is not None else {}
        )
        
        # Save
        np.savez_compressed(out_base + "_proc.npz", labelmask=labelmask,
                            labelmask_expanded=labelmask_expanded,
                            mask_yellow=mask_yellow, **selected_lum_data)

    # Plots
    
    if config4.save_overview_pdf:

        # Overview plot of the analyzed image
        ara_plot.plot_image_overview(
            image_name, img_bright, labelmask, labelmask_expanded,
            position_names, mask_yellow, lum_data, img_lum_aligned_bgcorr,
            out_base + "_overview.pdf", config4.resolution_overview
            )
        
    if config4.save_plant_pdfs:

        # Plant-specific output directory
        dir_plants = os.path.join(os.path.dirname(out_base), "per_plant", os.path.basename(out_base))        
        os.makedirs(dir_plants, exist_ok=True)

        # Generate plots
        for _, plant_row in plants_df[plants_df["plant_present"]].iterrows():
            ara_plot.plot_plant_detail(image_name, plant_row["label"], img_bright, img_rgb,
                                       labelmask, labelmask_expanded, mask_yellow,
                                       config4.color_params(), lum_data,
                                       img_lum_aligned_bgcorr, plant_row,
                                       os.path.join(dir_plants, f"{plant_row['position']}.pdf"),
                                       resolution=config4.resolution_plant)

    return plants_df, row_image_summary

################################################################################
# %% Batch


def get_list_segfiles(config4):
    """All segmentation files under dir_seg, relative to it, sorted."""

    # get all sample seg files
    list_segfiles = \
        sorted(
            glob.glob(
                config4.glob_pattern, 
                root_dir=config4.dir_seg, 
                recursive=True
                )
            )
    
    return list_segfiles


def save_config(config4, path_json):
    """Save the config used as JSON."""

    # convert to dict
    cfg_dict = asdict(config4)

    # save it as JSON
    with open(path_json, "w") as f:
        json.dump(cfg_dict, f, indent=2, default=str)


# %%

def process_directory(config4, max_files=None):
    """Process all segmentation files; write results_plants.csv and results_images.csv.

    Errors in a file are recorded in results_images.csv (status/error) and the
    batch continues. Returns (plants_df, images_df).
    """

    # Admin: make dirs and load seeds, position names and image transformation file
    os.makedirs(config4.dir_output, exist_ok=True)
    seedmask_positions = ara_plant.load_seedmask_positions(
        config4.resolve(config4.seed_mask_path))
    position_names = ara_plant.load_position_names(
        config4.resolve(config4.position_names_path), seedmask_positions)
    matrix_lum_to_rgb = get_transform(config4)

    # Get list of samples that were segmented
    list_segfiles = get_list_segfiles(config4)[:max_files]

    # Process file by file
    all_plants, all_images = [], []
    for idx, relpath_segfile in enumerate(list_segfiles):
        # idx, relpath_segfile = 0, list_segfiles[0]  # debug
        
        print(f"Processing file {idx + 1}/{len(list_segfiles)}: {relpath_segfile}")

        # process sample, try/except to keep loop going in case failure
        try:
                        
            # process sample, collect per-plant and per-image data
            plants_df, row_image_summary = \
                process_single_file(
                    relpath_segfile, config4, 
                    seedmask_positions, position_names, 
                    matrix_lum_to_rgb
                    )

            # track results
            all_plants.append(plants_df)            
            all_images.append(row_image_summary)
            
        except Exception as e:
            
            # put full traceback on screen
            traceback.print_exc()
            
            # set the result to error summary
            row_image_summary = {
                "image": os.path.basename(relpath_segfile),
                "status": "error",
                "error": repr(e),
            }
            all_images.append(row_image_summary)        

    # Create and save combined tables 
    plants_df = pd.concat(all_plants, ignore_index=True) if all_plants else pd.DataFrame()
    images_df = pd.DataFrame(all_images)
    plants_df.to_csv(os.path.join(config4.dir_output, "results_plants.csv"), index=False)
    images_df.to_csv(os.path.join(config4.dir_output, "results_images.csv"), index=False)
    
    # Save the config used
    save_config(config4, os.path.join(config4.dir_output, "config_used.json"))
    
    return plants_df, images_df
