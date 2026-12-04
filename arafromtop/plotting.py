
"""Plots for phase-4 postprocessing: per-image overview and per-plant detail.

Code written by Claude Opus 5.5 (Anthropic).
"""

################################################################################
# %% Libraries

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi

import skimage as sk

################################################################################
# %% Style

COLOR_PLANT_CONTOUR = "white"
COLOR_EXPANDED_ROI = "deepskyblue"   # expanded ROI used for luminescence assignment
COLOR_SPOTS = "red"
COLOR_YELLOW = (1.0, 0.85, 0.0)      # yellow cutoffs (bars), yellow tissue on luminescence
COLOR_GREEN = (0.1, 0.6, 0.1)        # green cutoffs (bars)
COLOR_YELLOW_CONTOUR = "red"         # outline of yellow tissue on RGB
COLOR_UNCLASSIFIED_CONTOUR = "black" # outline of unclassified (not green/yellow) tissue
CROP_MARGIN = 30                     # margin around the plant in the per-plant plot (px)
# image.composite_image=False: by default matplotlib merges all images in one axes
# into a single image when saving a PDF; for the full-size RGB + overlay this
# shifted the image relative to the contours
FIG_RC = {"font.size": 6, "font.family": "Arial", "image.composite_image": False}
TEXT_BBOX = dict(facecolor="black", edgecolor="none", boxstyle="square,pad=0.2", alpha=.5)


def get_cmap_positions(n_positions):
    """Colormap with one fixed, bright colour per tray position (index 0 = black)."""

    # Random colours between min_brightness and 1; fixed seed, so the same in each image
    min_brightness = 0.6
    rng = np.random.default_rng(seed=0)
    colors = np.zeros((n_positions + 1, 3))
    colors[1:] = rng.random((n_positions, 3)) * (1 - min_brightness) + min_brightness

    cmap = mpl.colors.ListedColormap(colors)
    return cmap

################################################################################
# %% Drawing helpers


def get_crop_slices(mask, margin):
    """Bounding-box slices around a boolean mask, with a margin (within the image)."""

    # Bounding box plus margin
    rows, cols = np.nonzero(mask)
    row_start, row_end = max(rows.min() - margin, 0), min(rows.max() + margin + 1, mask.shape[0])
    col_start, col_end = max(cols.min() - margin, 0), min(cols.max() + margin + 1, mask.shape[1])

    slices_crop = (slice(row_start, row_end), slice(col_start, col_end))
    return slices_crop


def draw_label_contours(ax, labelmask, color, linewidth):
    """Draw the outline of each label; contours are computed per bounding box (fast)."""

    for prop in sk.measure.regionprops(labelmask):
        # Crop to this label, with a 1 px margin so the outline is closed
        mask_label = labelmask == prop.label
        slices_crop = get_crop_slices(mask_label, margin=1)

        # Draw at the original position in the image
        rows, cols = [np.arange(s.start, s.stop) for s in slices_crop]
        ax.contour(cols, rows, mask_label[slices_crop], levels=[0.5],
                   colors=color, linewidths=linewidth)


def draw_position_names(ax, labelmask, position_names, cmap):
    """Write the tray position (e.g. A1) at the top-left of each plant."""

    for prop in sk.measure.regionprops(labelmask):
        row_top, col_left = prop.bbox[:2]
        ax.text(col_left, row_top, position_names[prop.label], color=cmap(prop.label),
                fontsize=4, ha="center", va="center", bbox=TEXT_BBOX)


def show_lum(ax, img_lum_aligned_bgcorr):
    """Show background-subtracted luminescence (RGB frame), with a color bar below it."""

    # Upper display limit: 99.9th percentile of the signal, at least 1
    pixels_signal = img_lum_aligned_bgcorr[img_lum_aligned_bgcorr > 0]
    if pixels_signal.size > 0:
        vmax = max(np.percentile(pixels_signal, 99.9), 1)
    else:
        vmax = 1

    # Draw the image (background is black)
    image_lum = ax.imshow(img_lum_aligned_bgcorr, cmap="magma", vmin=0, vmax=vmax,
                          interpolation="nearest")

    # Color bar below the picture (inset, so the picture keeps its size)
    ax_colorbar = ax.inset_axes([0, -0.06, 1, 0.03])
    ax.figure.colorbar(image_lum, cax=ax_colorbar, orientation="horizontal")
    ax_colorbar.set_xlabel("Intensity (background-subtracted)", labelpad=1)

################################################################################
# %% Per-image overview


def plot_image_overview(title, img_bright, labelmask, labelmask_expanded, position_names,
                        mask_yellow, lum_data, path_pdf, config4):
    """Save a 3-panel overview: RGB + ROIs, label mask, luminescence."""

    # One colour per tray position
    max_label = max(position_names)
    cmap = get_cmap_positions(max_label)

    with plt.rc_context(FIG_RC):
        # Figure with room for the heading (top) and the color bar (bottom)
        fig, axs = plt.subplots(1, 3, figsize=(18 / 2.54, 10.3 / 2.54))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.14, wspace=0.08)

        # Panel 1: RGB with plant contours, expanded ROIs, yellow tissue (on top) and names
        axs[0].imshow(img_bright)
        draw_label_contours(axs[0], labelmask, COLOR_PLANT_CONTOUR, linewidth=0.05)
        if lum_data is not None:
            draw_label_contours(axs[0], labelmask_expanded, COLOR_EXPANDED_ROI, linewidth=0.05)
        draw_label_contours(axs[0], labelmask * mask_yellow, COLOR_YELLOW_CONTOUR, linewidth=0.05)
        draw_position_names(axs[0], labelmask, position_names, cmap)
        axs[0].set_title(f"RGB (gamma {config4.gamma})")

        # Panel 2: label mask, colours fixed per tray position
        axs[1].imshow(labelmask, cmap=cmap, vmin=0, vmax=max_label, interpolation="nearest")
        draw_position_names(axs[1], labelmask, position_names, cmap)
        axs[1].set_title("plant labels")

        # Panel 3: luminescence with plant contours, expanded ROIs and all spots
        if lum_data is not None:
            mask_spots = (lum_data["spot_lbl"] > 0) | (lum_data["spot_lbl_outside"] > 0)
            n_spots_assigned = lum_data["spot_lbl"].max()
            n_spots_unassigned = lum_data["spot_lbl_outside"].max()
            show_lum(axs[2], lum_data["img_lum_aligned_bgcorr"])
            draw_label_contours(axs[2], labelmask, COLOR_PLANT_CONTOUR, linewidth=0.05)
            draw_label_contours(axs[2], labelmask_expanded, COLOR_EXPANDED_ROI, linewidth=0.05)
            axs[2].contour(mask_spots, levels=[0.5], colors=COLOR_SPOTS, linewidths=0.05)
            axs[2].set_title("luminescence (background-subtracted)")
            fig.suptitle(f"{title}\nluminescence cutoff > {lum_data['cutoff']:.1f}, "
                         f"assigned spots: {n_spots_assigned}, "
                         f"unassigned spots: {n_spots_unassigned}")
        else:
            axs[2].set_title("no ES image")
            fig.suptitle(title)

        # Remove ticks
        for ax in axs:
            ax.set_xticks([]); ax.set_yticks([])

        # Save
        fig.savefig(path_pdf, dpi=config4.resolution_overview)
        plt.close(fig)

################################################################################
# %% Per-plant detail


def draw_histogram_with_cutoffs(ax, values, title, xlabel, xlim, cutoffs, ranges):
    """Histogram with vertical lines at the cutoffs.

    `ranges` is a list of (low, high, color); each is drawn as a coloured bar above the
    histogram (stacked, one row per range), e.g. the values accepted as green / yellow.
    """

    # Histogram and cutoffs
    ax.hist(values, bins=100, range=xlim, color="0.4")
    for cutoff in cutoffs:
        ax.axvline(cutoff, color="k", linestyle="--", linewidth=0.5)

    # Bars above the axes: x in data units, y in axes fraction
    for idx, (low, high, color) in enumerate(ranges):
        ax.hlines(y=1.06 + 0.1 * idx, xmin=low, xmax=high, colors=[color], linewidth=2,
                  transform=ax.get_xaxis_transform(), clip_on=False)

    # Title (above the bars) and labels
    ax.set_title(title, pad=8)
    ax.set_xlabel(xlabel, labelpad=1)
    ax.set_yticks([])


def draw_color_histograms(fig, gridspec_panel, pixels_rgb, config4):
    """Histograms of R, G, B, hue and saturation of the plant pixels, with the HSV cutoffs."""

    # Three histograms below each other
    gridspec_hists = gridspec_panel.subgridspec(3, 1, hspace=1.6)
    axs = [fig.add_subplot(gridspec_hists[idx]) for idx in range(3)]

    # R, G, B
    for idx, color in enumerate(["red", "green", "blue"]):
        axs[0].hist(pixels_rgb[:, idx], bins=64, range=(0, 255),
                    histtype="step", color=color, linewidth=0.6)
    axs[0].set_title("Red, green and blue")
    axs[0].set_xlabel("Intensity", labelpad=1)
    axs[0].set_yticks([])

    # Convert to HSV
    pixels_hsv = sk.color.rgb2hsv(pixels_rgb)
        # N x 3 (this plant's pixels), all channels 0..1

    # Hue (cutoffs as a set, as yellow and green share a limit)
    draw_histogram_with_cutoffs(
        axs[1], pixels_hsv[:, 0] * 360, title="Hue", xlabel="Angle (degrees)", xlim=(0, 180),
        cutoffs={*config4.yellow_hue_range, *config4.green_hue_range},
        ranges=[(*config4.yellow_hue_range, COLOR_YELLOW),
                (*config4.green_hue_range, COLOR_GREEN)])

    # Saturation
    draw_histogram_with_cutoffs(
        axs[2], pixels_hsv[:, 1], title="Saturation", xlabel="Fraction", xlim=(0, 1),
        cutoffs=[config4.yellow_min_saturation, config4.green_min_saturation],
        ranges=[(config4.yellow_min_saturation, 1, COLOR_YELLOW),
                (config4.green_min_saturation, 1, COLOR_GREEN)])


def draw_lum_histogram(ax, pixels_lum, pixels_spot_lbl, cutoff):
    """Histogram of the raw ES values in the expanded ROI, with the cutoff and spot medians."""

    # Histogram (one bin per ES value) with the cutoff
    bins = np.arange(pixels_lum.min(), pixels_lum.max() + 2) - 0.5
    ax.hist(pixels_lum, bins=bins, color="0.4", log=True)
    ax.axvline(cutoff, color="k", linestyle="--", linewidth=0.5)

    # Median per spot
    spot_ids = np.unique(pixels_spot_lbl[pixels_spot_lbl > 0])
    medians = ndi.median(pixels_lum, pixels_spot_lbl, spot_ids)
    ax.plot(medians, np.ones(len(medians)), "|", color=COLOR_SPOTS, markersize=6)

    # Title and label
    ax.set_title("Luminescence in ROI (red: spot medians)")
    ax.set_xlabel("Intensity (raw ES value)", labelpad=1)


def draw_plant_stats(ax, plant_row):
    """Write the statistics of this plant: areas (left) and luminescence (right, if available)."""

    list_stats_area = ["plant_area_px", "green_area_px", "yellow_area_px",
                       "unclassified_area_px", "yellow_pct"]
    list_stats_lum = ["nr_spots", "spot_area_px", "spot_area_pct", "spots_max_median",
                      "spots_min_median", "spots_max_mean", "spots_min_mean",
                      "spots_allpixels_median", "spots_allpixels_mean", "largest_spot_area_px",
                      "smallest_spot_area_px", "lum_max", "lum_integrated"]

    # One column per group
    for x_column, list_stats in [(0, list_stats_area), (0.55, list_stats_lum)]:
        # One line per statistic (floats with 4 digits); without ES image, there are no lum columns
        list_lines = []
        for stat in list_stats:
            if stat not in plant_row:
                continue
            elif isinstance(plant_row[stat], float):
                list_lines.append(f"{stat}: {plant_row[stat]:.4g}")
            else:
                list_lines.append(f"{stat}: {plant_row[stat]}")
        ax.text(x_column, 1, "\n".join(list_lines), va="top", family="monospace", fontsize=4.5)

    # Heading
    ax.set_title("Plant stats", loc="left", fontweight="bold")
    ax.axis("off")


def plot_plant_detail(title, img_bright, img_rgb, labelmask, labelmask_expanded, mask_green,
                      mask_yellow, lum_data, plant_row, path_pdf, config4):
    """Save a 4-panel per-plant figure: RGB / luminescence crops (top), statistics (bottom).

    `plant_row` is the row of this plant in plants_df (see `measure_plants`).
    """

    # Crop around the expanded ROI
    lbl_plant = plant_row["label"]
    slices_crop = get_crop_slices(labelmask_expanded == lbl_plant, CROP_MARGIN)

    # Masks of this plant, cropped
    mask_plant = labelmask[slices_crop] == lbl_plant
    mask_plant_expanded = labelmask_expanded[slices_crop] == lbl_plant
    mask_plant_yellow = mask_yellow[slices_crop] & mask_plant
    mask_plant_unclassified = mask_plant & ~mask_green[slices_crop] & ~mask_plant_yellow
        # plt.imshow(mask_plant)

    with plt.rc_context(FIG_RC):
        fig = plt.figure(figsize=(16 / 2.54, 16 / 2.54))
        gridspec_fig = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=0.35,
                                        top=0.9, bottom=0.07)
        fig.suptitle(f"{title} — {plant_row['position']}")

        # Top left: RGB with unclassified tissue (under the plant contour), plant contour,
        # expanded ROI and yellow tissue (on top)
        ax_rgb = fig.add_subplot(gridspec_fig[0, 0])
        ax_rgb.imshow(img_bright[slices_crop])
        ax_rgb.contour(mask_plant_unclassified, levels=[0.5], colors=COLOR_UNCLASSIFIED_CONTOUR,
                       linewidths=0.3)
        ax_rgb.contour(mask_plant, levels=[0.5], colors=COLOR_PLANT_CONTOUR, linewidths=0.3)
        if lum_data is not None:
            ax_rgb.contour(mask_plant_expanded, levels=[0.5], colors=COLOR_EXPANDED_ROI,
                           linewidths=0.3)
        ax_rgb.contour(mask_plant_yellow, levels=[0.5], colors=COLOR_YELLOW_CONTOUR,
                       linewidths=0.3)
        ax_rgb.set_title(f"RGB (gamma {config4.gamma}),\n"
                         "yellow (red) and unclassified (black) tissue")
        ax_rgb.set_xticks([]); ax_rgb.set_yticks([])

        # Bottom left: colour histograms of the plant pixels
        pixels_rgb = img_rgb[slices_crop][mask_plant]
        draw_color_histograms(fig, gridspec_fig[1, 0], pixels_rgb, config4)

        # Bottom right, lower half: statistics as text
        gridspec_right = gridspec_fig[1, 1].subgridspec(2, 1, hspace=0.6)
        draw_plant_stats(fig.add_subplot(gridspec_right[1]), plant_row)

        # Right: luminescence (if available)
        ax_lum = fig.add_subplot(gridspec_fig[0, 1])
        ax_lum.set_xticks([]); ax_lum.set_yticks([])
        if lum_data is not None:
            # Spots of this plant (spots are split at ROI boundaries, so all in its ROI)
            spot_lbl_plant = lum_data["spot_lbl"][slices_crop] * mask_plant_expanded

            # Top right: luminescence with plant contour, expanded ROI, yellow tissue and
            # spots (on top)
            show_lum(ax_lum, lum_data["img_lum_aligned_bgcorr"][slices_crop])
            ax_lum.contour(mask_plant, levels=[0.5], colors=COLOR_PLANT_CONTOUR, linewidths=0.3)
            ax_lum.contour(mask_plant_expanded, levels=[0.5], colors=COLOR_EXPANDED_ROI,
                           linewidths=0.3)
            ax_lum.contour(mask_plant_yellow, levels=[0.5], colors=[COLOR_YELLOW],
                           linewidths=0.3)
            ax_lum.contour(spot_lbl_plant > 0, levels=[0.5], colors=COLOR_SPOTS, linewidths=0.3)
            ax_lum.set_title("luminescence (background-subtracted)")

            # Bottom right, upper half: histogram of the pixels in the expanded ROI
            pixels_lum = lum_data["img_lum_aligned"][slices_crop][mask_plant_expanded]
            pixels_spot_lbl = spot_lbl_plant[mask_plant_expanded]
            draw_lum_histogram(fig.add_subplot(gridspec_right[0]), pixels_lum, pixels_spot_lbl,
                               lum_data["cutoff"])
        else:
            ax_lum.set_title("no ES image")

        # Save
        fig.savefig(path_pdf, dpi=config4.resolution_plant)
        plt.close(fig)
