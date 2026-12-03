
"""Luminescence (ES camera) spot detection and per-plant statistics.

Background and cutoff are estimated on the raw ES image. The ES image is then
warped once into the RGB frame (nearest neighbour, so values stay the original
8-bit values), and spot detection, assignment and statistics are all done there,
as in the old Digital_phenotyper. Areas are in RGB pixels; since each ES pixel
covers ~1.75 RGB pixels, `lum_integrated` is divided by that ratio (ES-pixel units).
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


def detect_spots(lum, cutoff, min_spot_size=2, max_spot_size=500, exclude_oversized=False):
    """Label the spots (connected pixels > cutoff); return (spot_lbl, oversized).

    Spots smaller than `min_spot_size` px are removed. Spots larger than
    `max_spot_size` px set the `oversized` flag, and are removed if
    `exclude_oversized`. Sizes are in pixels of the frame of `lum` (RGB frame here).
    """

    # Threshold and label connected pixels
    spot_lbl = sk.measure.label(lum > cutoff)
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


def expand_plant_rois(labelmask, assign_radius=15):
    """Grow each plant ROI into background by `assign_radius` RGB px.

    This absorbs the slight misalignment between ES and RGB. Original plant
    pixels are kept, and gaps between neighbouring plants are split by the
    nearest plant edge, so neighbours don't overlap.
    """
    labelmask_expanded = sk.segmentation.expand_labels(labelmask, distance=assign_radius)
    return labelmask_expanded


def assign_spots_to_plants(spot_lbl, labelmask_expanded):
    """Return an array mapping spot id -> plant label (0 = unassigned).

    Each spot goes to the (expanded) plant ROI it overlaps most.
    """
    n_spots = int(spot_lbl.max())
    spot_to_plant = np.zeros(n_spots + 1, dtype=int)

    # Count overlapping pixels per (spot, plant) pair
    overlap = (spot_lbl > 0) & (labelmask_expanded > 0)
    pairs, counts = np.unique(np.stack([spot_lbl[overlap], labelmask_expanded[overlap]]),
                              axis=1, return_counts=True)

    # For each spot, keep the plant with the largest overlap (sort by count, so
    # the last assignment per spot is the largest)
    order = np.argsort(counts)
    spot_to_plant[pairs[0, order]] = pairs[1, order]
    return spot_to_plant

################################################################################
# %% Statistics


def spot_table(lum_sub, spot_lbl):
    """Per-spot area (px) and median/mean of background-subtracted intensity."""
    n_spots = int(spot_lbl.max())
    idx = np.arange(1, n_spots + 1)

    area_px = np.bincount(spot_lbl.ravel(), minlength=n_spots + 1)[1:]
    if n_spots == 0:
        return {"area_px": area_px, "median": np.array([]), "mean": np.array([])}
    medians = np.asarray(ndi.median(lum_sub, spot_lbl, idx))
    means = np.asarray(ndi.mean(lum_sub, spot_lbl, idx))
    spots = {"area_px": area_px, "median": medians, "mean": means}
    return spots


def plant_lum_stats(lum_res, plant_label, plant_area_px):
    """Luminescence statistics for one plant, from the output of `analyse_luminescence`."""

    # Spots of this plant (spot ids start at 1, arrays in `spots` at 0)
    spots = lum_res["spots"]
    spot_ids = np.flatnonzero(lum_res["spot_to_plant"] == plant_label)
    spot_ids = spot_ids[spot_ids > 0]
    areas = spots["area_px"][spot_ids - 1]
    medians = spots["median"][spot_ids - 1]
    means = spots["mean"][spot_ids - 1]

    # Pixel values within the plant's spots, and within its expanded ROI
    lum_sub = lum_res["lum_sub"]
    spot_pixels = (lum_sub[np.isin(lum_res["spot_lbl"], spot_ids)] if spot_ids.size
                   else np.array([]))
    roi = lum_res["labelmask_expanded"] == plant_label
    has_spots = spot_ids.size > 0

    # Sum over the ROI in ES-pixel units (each ES pixel is repeated over ~1.75 RGB pixels)
    lum_integrated = (float(lum_sub[roi].sum()) / lum_res["pixel_area_ratio"] if roi.any()
                      else np.nan)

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
        "lum_max": int(lum_res["lum_aligned"][roi].max()) if roi.any() else np.nan,
        "lum_integrated": lum_integrated,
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
    lum_aligned = ara_cal.warp_lum_to_rgb(img_lum, matrix_lum_to_rgb, labelmask.shape,
                                      cval=background)
    lum_sub = np.clip(lum_aligned - background, 0, None)
    pixel_area_ratio = ara_cal.get_pixel_area_ratio(matrix_lum_to_rgb, img_lum.shape)
        # plt.imshow(lum_sub)

    # Create labeled mask for the spots
    spot_lbl, oversized = detect_spots(lum_aligned, cutoff, config4.min_spot_size,
                                       config4.max_spot_size, config4.exclude_oversized)
        # plt.imshow(spot_lbl)

    # Expanded plant ROIs, and spot assignment
    labelmask_expanded = expand_plant_rois(labelmask, config4.assign_radius)
    spot_to_plant = assign_spots_to_plants(spot_lbl, labelmask_expanded)

    # Image-level values
    image_stats = {
        "lum_available": True,
        "lum_mode": background,
        "lum_sigma_below": sigma_below,
        "lum_cutoff": cutoff,
        "lum_global_mean": float(img_lum[img_lum > img_lum.min()].mean()) if (img_lum > img_lum.min()).any() else 0.0,
        "lum_n_saturated_px": int((img_lum >= 255).sum()),
        "lum_pixel_area_ratio": pixel_area_ratio,
        "n_spots_total": int(spot_lbl.max()),
        "n_spots_unassigned": int((spot_to_plant[1:] == 0).sum()),
        "warning_oversized_spot": oversized,
        "warning_channels_differ": channels_differ,
    }

    # Collect results (images in the RGB frame)
    lum_res = {"lum_aligned": lum_aligned, "lum_sub": lum_sub, "background": background,
               "cutoff": cutoff, "pixel_area_ratio": pixel_area_ratio,
               "spot_lbl": spot_lbl, "labelmask_expanded": labelmask_expanded,
               "spot_to_plant": spot_to_plant, "spots": spot_table(lum_sub, spot_lbl),
               "image_stats": image_stats}

    return lum_res
