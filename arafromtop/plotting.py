
"""Plots for phase-4 postprocessing: per-image overview and per-plant detail."""

################################################################################
# %% Libraries

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi

from matplotlib.colors import ListedColormap
import skimage as sk

################################################################################
# %% Style

COLOR_PLANT_CONTOUR = "white"
COLOR_EXPANDED_ROI = "deepskyblue"   # expanded ROI used for luminescence assignment
COLOR_SPOTS = "red"
COLOR_YELLOW = (1.0, 0.85, 0.0)
COLOR_GREEN = (0.1, 0.6, 0.1)
COLOR_YELLOW_CONTOUR = "red"         # outline of yellow tissue in the per-plant plot
# image.composite_image=False: by default matplotlib merges all images in one axes
# into a single image when saving a PDF; for the full-size RGB + overlay this
# shifted the image relative to the contours
FIG_RC = {"font.size": 6, "font.family": "Arial", "image.composite_image": False}
TEXT_BBOX = dict(facecolor="black", edgecolor="none", boxstyle="square,pad=0.2", alpha=.5)


def cmap_positions(n_positions, min_brightness=0.6, seed=0):
    """Colormap with one fixed colour per tray position (index 0 = black)."""
    rng = np.random.default_rng(seed)
    colors = np.zeros((n_positions + 1, 3))
    colors[1:] = rng.random((n_positions, 3)) * (1 - min_brightness) + min_brightness
    cmap = ListedColormap(colors)
    return cmap

################################################################################
# %% Drawing helpers


def contour_labels(ax, labelmask, color, linewidth):
    """Draw the outline of each label; contours are computed per bounding box (fast)."""
    for prop in sk.measure.regionprops(labelmask):
        r0, c0, r1, c1 = prop.bbox
        r0, c0 = max(r0 - 1, 0), max(c0 - 1, 0)
        r1, c1 = min(r1 + 1, labelmask.shape[0]), min(c1 + 1, labelmask.shape[1])
        sub = labelmask[r0:r1, c0:c1] == prop.label
        ax.contour(np.arange(c0, c1), np.arange(r0, r1), sub, levels=[0.5],
                   colors=color, linewidths=linewidth)


def overlay_mask(ax, mask, color, alpha=0.8):
    """Show a boolean mask as a coloured, semi-transparent layer."""
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask] = (*color, alpha)
    ax.imshow(rgba, interpolation="nearest")


def show_lum(ax, lum_disp, vmax=None):
    """Show background-subtracted luminescence (RGB frame); background is black."""
    vmax = vmax or max(np.percentile(lum_disp[lum_disp > 0], 99.9) if (lum_disp > 0).any() else 1, 1)
    ax.imshow(lum_disp, cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")


def label_positions(ax, labelmask, position_names, cmap):
    """Write the tray position (e.g. A1) at the top-left of each plant."""
    for prop in sk.measure.regionprops(labelmask):
        ytop, xleft = prop.bbox[:2]
        ax.text(xleft, ytop, position_names[prop.label], color=cmap(prop.label),
                fontsize=4, ha="center", va="center", bbox=TEXT_BBOX)

################################################################################
# %% Per-image overview


def plot_image_overview(title, img_bright, labelmask, position_names, yellow_mask, lum_data,
                        lum_disp, path_pdf, dpi=1200):
    """Save a 3-panel overview: RGB + ROIs, label mask, luminescence on grey RGB."""

    # One colour per tray position
    max_label = max(position_names)
    cmap = cmap_positions(max_label)

    with plt.rc_context(FIG_RC):
        fig, axs = plt.subplots(1, 3, figsize=(18 / 2.54, 8.5 / 2.54))
        fig.suptitle(title)

        # Panel 1: RGB with plant contours, expanded ROIs, yellow tissue (red) and labels
        axs[0].imshow(img_bright)
        contour_labels(axs[0], labelmask, COLOR_PLANT_CONTOUR, 0.05)
        if lum_data is not None:
            contour_labels(axs[0], lum_data["labelmask_expanded"], COLOR_EXPANDED_ROI, 0.05)
        # Yellow outline after the plant outline (on top); per plant, for speed
        contour_labels(axs[0], labelmask * yellow_mask, COLOR_YELLOW_CONTOUR, 0.05)
        label_positions(axs[0], labelmask, position_names, cmap)

        # Panel 2: label mask, colours fixed per tray position
        axs[1].imshow(labelmask, cmap=cmap, vmin=0, vmax=max_label, interpolation="nearest")
        label_positions(axs[1], labelmask, position_names, cmap)

        # Panel 3: luminescence (warped to the RGB frame) with the ROI contours
        if lum_data is not None:
            show_lum(axs[2], lum_disp)
            contour_labels(axs[2], labelmask, COLOR_PLANT_CONTOUR, 0.05)
            contour_labels(axs[2], lum_data["labelmask_expanded"], COLOR_EXPANDED_ROI, 0.05)
            spot_mask_all = (lum_data["spot_lbl"] > 0) | (lum_data["spot_lbl_outside"] > 0)
            axs[2].contour(spot_mask_all, levels=[0.5], colors=COLOR_SPOTS,
                           linewidths=0.05)
            fig.suptitle(f"{title}\nluminescence cutoff > {lum_data['cutoff']:.1f}, "
                         f"unassigned spots: {lum_data['spot_lbl_outside'].max()}")
        else:
            axs[2].set_title("no ES image")

        for ax in axs:
            ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(path_pdf, dpi=dpi)
        plt.close(fig)

################################################################################
# %% Per-plant detail


def crop_slices(mask, margin, shape):
    """Bounding-box slices around a boolean mask, with a margin."""
    rows, cols = np.nonzero(mask)
    r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin + 1, shape[0])
    c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin + 1, shape[1])
    sl = (slice(r0, r1), slice(c0, c1))
    return sl


def hist_with_cutoffs(ax, values, cutoffs, xlabel, ranges=(), bins=100, xlim=None):
    """Histogram of finite values with vertical lines at the cutoffs.

    `ranges` is a list of (low, high, color); each is drawn as a coloured bar above the
    histogram (stacked, one row per range), e.g. the values accepted as green / yellow.
    """
    values = values[np.isfinite(values)]
    ax.hist(values, bins=bins, range=xlim, color="0.4")
    for c in cutoffs:
        ax.axvline(c, color="k", linestyle="--", linewidth=0.5)

    # Bars above the axes: x in data units, y in axes fraction
    for idx, (low, high, color) in enumerate(ranges):
        ax.hlines(y=1.06 + 0.1 * idx, xmin=low, xmax=high, colors=[color], linewidth=2,
                  transform=ax.get_xaxis_transform(), clip_on=False)

    ax.set_xlabel(xlabel, labelpad=1)
    ax.set_yticks([])


def plot_plant_detail(title, plant_label, img_bright, img_rgb, labelmask, mask_yellow,
                      color_params, lum_data, lum_disp, plant_row, path_pdf, margin=30, dpi=300):
    """Save a 4-panel per-plant figure: RGB / luminescence crops (top), statistics (bottom).

    `color_params` holds the HSV cutoffs (config4.color_params()), drawn in the histograms.
    """

    # Crop around the expanded ROI (or the plant if there's no luminescence)
    roi_mask = (lum_data["labelmask_expanded"] if lum_data is not None else labelmask) == plant_label
    sl = crop_slices(roi_mask, margin, labelmask.shape)
    plant_mask = labelmask == plant_label
    plant_crop = plant_mask[sl].astype(int)

    with plt.rc_context(FIG_RC):
        fig = plt.figure(figsize=(16 / 2.54, 16 / 2.54))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
        fig.suptitle(f"{title} — {plant_row['position']}")

        # Top left: RGB crop with plant contour, yellow tissue (red outline), expanded ROI
        ax = fig.add_subplot(gs[0, 0])
        ax.imshow(img_bright[sl])
        ax.contour(plant_crop, levels=[0.5], colors=COLOR_PLANT_CONTOUR, linewidths=0.3)
        if lum_data is not None:
            ax.contour(roi_mask[sl], levels=[0.5], colors=COLOR_EXPANDED_ROI, linewidths=0.3)
        # Yellow outline last, so it lies on top of the plant outline
        ax.contour(mask_yellow[sl] & plant_mask[sl], levels=[0.5], colors=COLOR_YELLOW_CONTOUR,
                   linewidths=0.3)
        ax.set_title("RGB, yellow tissue (red)")
        ax.set_xticks([]); ax.set_yticks([])

        # Top right: luminescence crop with spots (ids) of this plant
        ax = fig.add_subplot(gs[0, 1])
        if lum_data is not None:
            # Spots of this plant (spots are split at ROI boundaries, so all in its ROI)
            spot_ids = np.unique(lum_data["spot_lbl"][roi_mask])
            spot_ids = spot_ids[spot_ids > 0]
            spot_crop = lum_data["spot_lbl"][sl]
            show_lum(ax, lum_disp[sl])
            ax.contour(plant_crop, levels=[0.5], colors=COLOR_PLANT_CONTOUR, linewidths=0.3)
            ax.contour(roi_mask[sl], levels=[0.5], colors=COLOR_EXPANDED_ROI, linewidths=0.3)
            ax.contour(np.isin(spot_crop, spot_ids), levels=[0.5], colors=COLOR_SPOTS,
                       linewidths=0.3)
            spot_crop_plant = np.where(np.isin(spot_crop, spot_ids), spot_crop, 0)
            for prop in sk.measure.regionprops(spot_crop_plant):
                ax.text(prop.centroid[1], prop.centroid[0], str(prop.label), color="cyan",
                        fontsize=3, ha="left", va="bottom")
            ax.set_title("luminescence (background-subtracted)")
        else:
            ax.set_title("no ES image")
        ax.set_xticks([]); ax.set_yticks([])

        # Bottom left: colour features of the plant pixels, with the cutoffs
        gs_bl = gs[1, 0].subgridspec(3, 1, hspace=0.9)
        ax = fig.add_subplot(gs_bl[0])
        for i, c in enumerate(["red", "green", "blue"]):
            ax.hist(img_rgb[..., i][sl][plant_mask[sl]], bins=64, range=(0, 255),
                    histtype="step", color=c, linewidth=0.6)
        ax.set_xlabel("R, G, B", labelpad=1); ax.set_yticks([])
        ax.set_title(f"green {plant_row['green_area_px']} px, yellow {plant_row['yellow_area_px']} px, "
                     f"unclassified {plant_row['unclassified_area_px']} px")

        # Hue and saturation of the plant pixels in the crop, with the cutoffs
        pixels_hsv = sk.color.rgb2hsv(img_rgb[plant_mask])
            # N x 3 (this plant's pixels), all channels 0..1
        hue = pixels_hsv[:, 0] * 360
        saturation = pixels_hsv[:, 1]
        cutoffs_hue = sorted({*color_params["yellow_hue_range"],
                              *color_params["green_hue_range"]})
        cutoffs_saturation = [color_params["green_min_saturation"],
                              color_params["yellow_min_saturation"]]

        # Ranges accepted as yellow / green, shown as bars above the histograms
        ranges_hue = [(*color_params["yellow_hue_range"], COLOR_YELLOW),
                      (*color_params["green_hue_range"], COLOR_GREEN)]
        ranges_saturation = [(color_params["yellow_min_saturation"], 1, COLOR_YELLOW),
                             (color_params["green_min_saturation"], 1, COLOR_GREEN)]

        # Draw the hue and saturation histograms
        ax = fig.add_subplot(gs_bl[1])
        hist_with_cutoffs(ax, hue, cutoffs_hue, "hue (deg)", ranges=ranges_hue,
                          xlim=(0, 180))
        ax = fig.add_subplot(gs_bl[2])
        hist_with_cutoffs(ax, saturation, cutoffs_saturation, "saturation",
                          ranges=ranges_saturation, xlim=(0, 1))

        # Bottom right: ES intensity in the expanded ROI, cutoff, spot medians, stats
        gs_br = gs[1, 1].subgridspec(2, 1, hspace=0.5)
        ax = fig.add_subplot(gs_br[0])
        if lum_data is not None:
            vals = lum_data["img_lum_aligned"][roi_mask]
            ax.hist(vals, bins=np.arange(vals.min(), vals.max() + 2) - 0.5, color="0.4", log=True)
            ax.axvline(lum_data["cutoff"], color="k", linestyle="--", linewidth=0.5)
            medians = ndi.median(vals, lum_data["spot_lbl"][roi_mask], spot_ids)
            ax.plot(medians, np.ones(len(medians)), "|", color=COLOR_SPOTS, markersize=6)
            ax.set_xlabel("raw ES value in expanded ROI (| = spot medians)", labelpad=1)
        ax_txt = fig.add_subplot(gs_br[1]); ax_txt.axis("off")
        if lum_data is not None:
            keys = ["nr_spots", "spot_area_px", "spot_area_pct", "spot_median_brightest",
                    "spot_median_dimmest", "spot_mean_brightest", "spot_mean_dimmest",
                    "spot_median_all", "spot_mean_all", "largest_spot_area_px",
                    "smallest_spot_area_px", "lum_max", "lum_integrated"]
            txt = "\n".join(f"{k}: {plant_row[k]:.4g}" if isinstance(plant_row[k], float)
                            else f"{k}: {plant_row[k]}" for k in keys)
            ax_txt.text(0, 1, txt, va="top", family="monospace", fontsize=4.5)

        fig.savefig(path_pdf, dpi=dpi)
        plt.close(fig)
