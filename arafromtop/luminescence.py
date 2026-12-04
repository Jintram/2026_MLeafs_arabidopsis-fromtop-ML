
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
# %% Image processing


def process_luminescence(path_lum, labelmask, matrix_lum_to_rgb, config4):
    """Align the ES image to the RGB frame and detect spots; return these as a dict (lum_data).

    `labelmask` is the plant ROI mask in the RGB frame; the luminescence settings
    (n_sigma, min_sigma_frac, spot sizes, assign_radius) are taken from config4.
    All returned images are in the RGB frame, except the raw ES image `img_lum`.
    Statistics are calculated from lum_data by `measure_plant_lum` and `measure_image_lum`.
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

    # Collect the images, label maps and values needed downstream
    lum_data = {
        "img_lum": img_lum,
        "img_lum_aligned": img_lum_aligned,
        "img_lum_aligned_bgcorr": img_lum_aligned_bgcorr,
        "labelmask_expanded": labelmask_expanded,
        "spot_lbl": spot_lbl,
        "spot_lbl_outside": spot_lbl_outside,
        "background": background,
        "sigma_below": sigma_below,
        "cutoff": cutoff,
        "channels_differ": channels_differ,
        "has_oversized_spot": oversized or oversized_outside,
    }

    return lum_data

################################################################################
# %% Statistics


def measure_plant_lum(lum_data, lbl_plant, plant_area_px):
    """Luminescence statistics for one (present) plant, from `process_luminescence` output."""

    # Pixels in the expanded ROI of this plant (1-D arrays); spots are split at ROI
    # boundaries, so all spots in the ROI belong to this plant
    mask_plant_expanded = lum_data["labelmask_expanded"] == lbl_plant
    pixels_spot_lbl = lum_data["spot_lbl"][mask_plant_expanded]
    pixels_lum = lum_data["img_lum_aligned"][mask_plant_expanded]
    pixels_lum_bgcorr = lum_data["img_lum_aligned_bgcorr"][mask_plant_expanded]
        # plt.imshow(mask_plant_expanded)
        # plt.imshow(lum_data["labelmask_expanded"])
        # plt.imshow(lum_data["spot_lbl"])

    # Spots of this plant, and the intensities of all their pixels
    spot_ids = np.unique(pixels_spot_lbl[pixels_spot_lbl > 0])
    pixels_lum_spots = pixels_lum_bgcorr[pixels_spot_lbl > 0]
    has_spots = spot_ids.size > 0

    # Area and intensity per spot
    areas = np.bincount(pixels_spot_lbl)[spot_ids]
    medians = np.asarray(ndi.median(pixels_lum_bgcorr, pixels_spot_lbl, spot_ids))
    means = np.asarray(ndi.mean(pixels_lum_bgcorr, pixels_spot_lbl, spot_ids))

    # Summarise per plant
    spot_area = int(areas.sum())
    plant_lum_stats = {
        "nr_spots": int(spot_ids.size),
        "spot_area_px": spot_area,
        "spot_area_pct": 100 * spot_area / plant_area_px,
        "spot_median_brightest": float(medians.max()) if has_spots else np.nan,
        "spot_median_dimmest": float(medians.min()) if has_spots else np.nan,
        "spot_mean_brightest": float(means.max()) if has_spots else np.nan,
        "spot_mean_dimmest": float(means.min()) if has_spots else np.nan,
        "spot_median_all": float(np.median(pixels_lum_spots)) if has_spots else np.nan,
        "spot_mean_all": float(np.mean(pixels_lum_spots)) if has_spots else np.nan,
        "largest_spot_area_px": int(areas.max()) if has_spots else 0,
        "smallest_spot_area_px": int(areas.min()) if has_spots else 0,
        "lum_max": int(pixels_lum.max()),
        "lum_integrated": float(pixels_lum_bgcorr.sum()),
    }
    return plant_lum_stats


def measure_image_lum(lum_data):
    """Luminescence statistics for the whole image, from the output of `process_luminescence`."""

    # Global intensity as in the old tool: mean of the raw pixels above the image minimum
    img_lum = lum_data["img_lum"]
    pixels_above_min = img_lum[img_lum > img_lum.min()]
    lum_global_mean = float(pixels_above_min.mean()) if pixels_above_min.size else 0.0

    # Spots are numbered 1..n, so the highest label is the number of spots
    n_spots_assigned = int(lum_data["spot_lbl"].max())
    n_spots_unassigned = int(lum_data["spot_lbl_outside"].max())

    # Collect the image-level values
    image_lum_stats = {
        "lum_available": True,
        "lum_mode": lum_data["background"],
        "lum_sigma_below": lum_data["sigma_below"],
        "lum_cutoff": lum_data["cutoff"],
        "lum_global_mean": lum_global_mean,
        "lum_n_saturated_px": int((img_lum >= 255).sum()),
        "n_spots_total": n_spots_assigned + n_spots_unassigned,
        "n_spots_unassigned": n_spots_unassigned,
        "warning_oversized_spot": lum_data["has_oversized_spot"],
        "warning_channels_differ": lum_data["channels_differ"],
    }
    return image_lum_stats
