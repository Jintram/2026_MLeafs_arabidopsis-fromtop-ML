
"""Luminescence (ES camera) spot detection and per-plant statistics.

Background and cutoff are estimated on the raw ES image. The ES image is then
warped once into the RGB frame (nearest neighbour, so values stay the original
8-bit values), and spot detection, assignment and statistics are all done there,
as in the old Digital_phenotyper. Areas and sums are over RGB pixels; each ES pixel
covers ~1.75 RGB pixels, so `lum_integrated` is ~1.75x an ES-native sum (a constant
factor for a given calibration).

Claude Opus 5.5 was used, all code human-checked or written
"""

################################################################################
# %% Libraries

import warnings

import imageio.v3 as iio
import numpy as np
import scipy.ndimage as ndi

import skimage as sk

import arafromtop.calibration as ara_cal

################################################################################
# %% Loading and background


def load_lum(path):
    """Load an ES image as a 2-D array; return (lum, channels_differ).

    The ES PNGs store grey copied over R=G=B (plus alpha), so channel 0 is used.
    If the channels ever differ, their mean is used instead and a warning raised.
    """
    img = iio.imread(path)
    if img.ndim == 2:
        lum = img.astype(np.int32)
        return lum, False

    # Check whether R, G, B are identical
    rgb = img[..., :3]
    channels_differ = not (np.array_equal(rgb[..., 0], rgb[..., 1])
                           and np.array_equal(rgb[..., 0], rgb[..., 2]))

    # Use channel 0, or the mean of R, G, B if they differ
    if channels_differ:
        warnings.warn(f"R, G, B differ in ES image {path}; using their mean.")
        lum = np.rint(rgb.mean(axis=2)).astype(np.int32)
    else:
        lum = rgb[..., 0].astype(np.int32)
    return lum, channels_differ


def estimate_background(lum):
    """Background = the mode of the image (most pixels are background)."""

    # Calculate background as mode
    background = int(np.bincount(lum.ravel()).argmax())
    
    return background


def estimate_cutoff(lum, background, n_sigma=5, min_sigma_frac=0.1):
    """Return (cutoff, sigma_below); signal is lum > cutoff.

    sigma_below is estimated from the pixels below the background, assuming the
    background distribution is symmetric around the background. Its minimum is
    `min_sigma_frac` * mode (relevant when the background is clipped at a floor).
    """

    # Spread of the lower half, mirrored
    below = lum[lum < background].astype(float)
    sigma_below = float(np.sqrt(np.mean((below - background) ** 2))) if below.size else 0.0

    # Cutoff, with the minimum sigma as fallback
    cutoff = float(background + max(n_sigma * sigma_below, n_sigma * min_sigma_frac * background))
    
    return cutoff, sigma_below

################################################################################
# %% Spot detection and assignment


def detect_spots(lum, cutoff, region_ids, min_spot_size=2, max_spot_size=500,
                 exclude_oversized=False):
    """Label the spots (connected pixels > cutoff within one region); return (spot_lbl, oversized).

    `region_ids` is an integer (or boolean) image, 0 = ignore. Only pixels with the
    same region id are connected, so spots are split at region boundaries (e.g. the
    expanded plant ROIs). Spots smaller than `min_spot_size` px are removed. Spots
    larger than `max_spot_size` px set the `oversized` flag, and are removed if
    `exclude_oversized`. Sizes are in pixels of the frame of `lum` (RGB frame here).
    """

    # Threshold and label connected pixels with the same region id
    spot_mask = (lum > cutoff)
    spot_mask_byregion = spot_mask * region_ids
    spot_lbl = sk.measure.label(spot_mask_byregion)
    sizes = np.bincount(spot_lbl.ravel())
    sizes[0] = 0

    # Remove small spots, flag (and optionally remove) large ones
    to_remove = sizes < min_spot_size
    oversized = bool(np.any(sizes > max_spot_size))
    if exclude_oversized:
        to_remove |= sizes > max_spot_size
    to_remove[0] = False
    spot_lbl[to_remove[spot_lbl]] = 0

    # Renumber the remaining spots 1..n
    spot_lbl = sk.segmentation.relabel_sequential(spot_lbl)[0]
        # plt.imshow(spot_lbl)
    
    return spot_lbl, oversized

################################################################################
# %% Statistics


def spot_table(img_lum_aligned_bgcorr, spot_lbl):
    """Per-spot area (px) and median/mean of background-subtracted intensity."""

    # Spots index
    n_spots = int(spot_lbl.max())
    idx = np.arange(1, n_spots + 1)

    # Calculate areas and intensity per spot
    area_px = np.bincount(spot_lbl.ravel(), minlength=n_spots + 1)[1:]
    medians = np.asarray(ndi.median(img_lum_aligned_bgcorr, spot_lbl, idx))
    means = np.asarray(ndi.mean(img_lum_aligned_bgcorr, spot_lbl, idx))
    
    return {"area_px": area_px, "median": medians, "mean": means}


def plant_lum_stats(lum_res, plant_label, plant_area_px):
    """Luminescence statistics for one plant, from the output of `analyse_luminescence`."""

    # Expanded ROI of this plant
    roi = lum_res["labelmask_expanded"] == plant_label

    # Spots of this plant: spots are split at ROI boundaries, so all spots in its ROI are its own
    spot_ids = np.unique(lum_res["spot_lbl"][roi])
    spot_ids = spot_ids[spot_ids > 0]

    # Spot properties (spot ids start at 1, arrays in `spots` at 0)
    spots = lum_res["spots"]
    areas = spots["area_px"][spot_ids - 1]
    medians = spots["median"][spot_ids - 1]
    means = spots["mean"][spot_ids - 1]

    # Pixel values within the plant's spots, and within its expanded ROI
    img_lum_aligned_bgcorr = lum_res["img_lum_aligned_bgcorr"]
    spot_pixels = (img_lum_aligned_bgcorr[np.isin(lum_res["spot_lbl"], spot_ids)] if spot_ids.size
                   else np.array([]))
    has_spots = spot_ids.size > 0

    spot_area = int(areas.sum())
    stats = {
        "nr_spots": int(spot_ids.size),
        "spot_area_px": spot_area,
        "spot_area_pct": 100 * spot_area / plant_area_px if plant_area_px > 0 else np.nan,
        "spot_median_brightest": float(medians.max()) if has_spots else np.nan,
        "spot_median_dimmest": float(medians.min()) if has_spots else np.nan,
        "spot_mean_brightest": float(means.max()) if has_spots else np.nan,
        "spot_mean_dimmest": float(means.min()) if has_spots else np.nan,
        "spot_median_all": float(np.median(spot_pixels)) if has_spots else np.nan,
        "spot_mean_all": float(np.mean(spot_pixels)) if has_spots else np.nan,
        "largest_spot_area_px": int(areas.max()) if has_spots else 0,
        "smallest_spot_area_px": int(areas.min()) if has_spots else 0,
        "lum_max": int(lum_res["img_lum_aligned"][roi].max()) if roi.any() else np.nan,
        "lum_integrated": float(img_lum_aligned_bgcorr[roi].sum()) if roi.any() else np.nan,
    }
    return stats

################################################################################
# %% Whole-image pipeline


def analyse_luminescence(path_lum, labelmask, matrix_lum_to_rgb, config4):
    """Detect spots and assign them to plants; return a dict with all intermediate results.

    `labelmask` is the plant ROI mask in the RGB frame; the luminescence settings
    (n_sigma, min_sigma_frac, spot sizes, assign_radius) are taken from config4.
    All returned images are in the RGB frame.
    """

    # Load image
    img_lum, channels_differ = load_lum(path_lum)
        # plt.imshow(img_lum)

    # Estimate background, spread around background and cutoff (raw ES image)
    background = estimate_background(img_lum)
    cutoff, sigma_below = estimate_cutoff(img_lum, background, config4.n_sigma,
                                          config4.min_sigma_frac)

    # Warp the ES image to match RGB image
    img_lum_aligned = ara_cal.warp_lum_to_rgb(img_lum, matrix_lum_to_rgb, labelmask.shape,
                                          cval=background)
    img_lum_aligned_bgcorr = np.clip(img_lum_aligned - background, 0, None)
        # plt.imshow(img_lum_aligned_bgcorr)

    # Expand plant ROIs by assign_radius RGB px to absorb ES/RGB misalignment; plants keep
    # their pixels, gaps between neighbours are split by nearest edge (no overlap)
    labelmask_expanded = sk.segmentation.expand_labels(labelmask, distance=config4.assign_radius)

    # Spots within the expanded plant ROIs (split at ROI boundaries), size-filtered
    spot_lbl, oversized = detect_spots(img_lum_aligned, cutoff, labelmask_expanded,
                                       config4.min_spot_size, config4.max_spot_size,
                                       config4.exclude_oversized)
        # plt.imshow(spot_lbl)

    # Spots outside all ROIs (same detection and size filter), for the unassigned count
    spot_lbl_outside, oversized_outside = detect_spots(img_lum_aligned, cutoff,
                                                       labelmask_expanded == 0,
                                                       config4.min_spot_size,
                                                       config4.max_spot_size,
                                                       config4.exclude_oversized)

    # Calculate/collect image-level values
    # (Will be entry in lum_results)
    image_stats = {
        "lum_available": True,
        "lum_mode": background,
        "lum_sigma_below": sigma_below,
        "lum_cutoff": cutoff,
        "lum_global_mean": float(img_lum[img_lum > img_lum.min()].mean()) if (img_lum > img_lum.min()).any() else 0.0,
        "lum_n_saturated_px": int((img_lum >= 255).sum()),
        "n_spots_total": int(spot_lbl.max() + spot_lbl_outside.max()),
        "n_spots_unassigned": int(spot_lbl_outside.max()),
        "warning_oversized_spot": oversized or oversized_outside,
        "warning_channels_differ": channels_differ,
    }

    # Calculate/collect results 
    lum_results = {
        "img_lum_aligned": img_lum_aligned, 
        "img_lum_aligned_bgcorr": img_lum_aligned_bgcorr,
        "background": background, 
        "cutoff": cutoff,
        "spot_lbl": spot_lbl, 
        "spot_lbl_outside": spot_lbl_outside,
        "labelmask_expanded": labelmask_expanded,
        "spots": spot_table(img_lum_aligned_bgcorr, spot_lbl), # spot stats
        "image_stats": image_stats}

    return lum_results
