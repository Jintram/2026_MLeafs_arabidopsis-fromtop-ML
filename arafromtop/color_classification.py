
"""Classification of plant pixels into green (healthy) and yellow (chlorotic).

A classifier is a function `classifier(img_rgb, plant_mask, params)` that returns
a dict with `green_mask`, `yellow_mask` and `debug`; `debug` holds `features`
(name -> full-image float array, NaN outside the plant mask) and `cutoffs`
(name -> list of threshold values), used for the histograms in the plots.
Swap the classifier via the config without changing anything else.
"""

################################################################################
# %% Libraries

import numpy as np
import scipy.ndimage as ndi
import skimage as sk

################################################################################
# %% Default parameters

# Taken from the old Digital_phenotyper HSV settings 
# (OpenCV units: H 0-180, S/V 0-255)
# YELLOW H 26-35, S >= 85, V >= 25; 
# GREEN H 36-70, S >= 50, V >= 25. (but S >= 85 used due to bug)
#
# Here, hue is in degrees (OpenCV H x 2); ranges are [low, high), 
PARAMS_HSV_DEFAULT = {
    "yellow_hue_range": (52, 72),   # hue (deg) counted as yellow, [low, high)
    "green_hue_range": (72, 142),   # hue (deg) counted as green, [low, high)
    "yellow_min_saturation": 0.33,  # minimal saturation (0-1) for yellow
    "green_min_saturation": 0.33,   # minimal saturation (0-1) for green
    "min_value": 25,                # minimal brightness, max(R, G, B) (0-255)
    # Side of the square used to open/close the yellow mask (0 = off). The old
    # tool used 10, but on a blurred image; on unblurred pixels 10 removes ~all
    # yellow, 3 only removes isolated pixels.
    "morph_size": 3,
}

################################################################################
# %% HSV-based classifier


def hsv_features(img_rgb, plant_mask):
    """Compute HSV hue (deg), saturation (0-1) and value (0-255) for plant pixels (NaN elsewhere).

    Only the plant pixels are converted (as an N x 3 array), which saves memory on
    the full-size image.
    """

    # Convert plant pixels to HSV (skimage: all channels 0-1)
    pixels_hsv = sk.color.rgb2hsv(img_rgb[..., :3][plant_mask])
    # plt.hist(pixels_hsv[:, 0] * 360, bins=180)  # debug

    # Place them back into full-size images, NaN outside the plant
    features = {}
    for idx, (name, scale) in enumerate([("hue", 360), ("saturation", 1), ("value", 255)]):
        feature = np.full(plant_mask.shape, np.nan, dtype=np.float32)
        feature[plant_mask] = pixels_hsv[:, idx] * scale
        features[name] = feature

    return features


def classify_hsv(img_rgb, plant_mask, params=None):
    """Split plant pixels into green / yellow using hue, saturation and value cutoffs."""

    # Parameters (defaults overridden by params) and features
    p = {**PARAMS_HSV_DEFAULT, **(params or {})}
    features = hsv_features(img_rgb, plant_mask)
    hue = features["hue"]

    # Raw rules (comparisons with NaN are False, so non-plant pixels drop out)
    bright_enough = features["value"] >= p["min_value"]
    yellow = (bright_enough
              & (features["saturation"] >= p["yellow_min_saturation"])
              & (hue >= p["yellow_hue_range"][0]) & (hue < p["yellow_hue_range"][1]))
    green = (bright_enough
             & (features["saturation"] >= p["green_min_saturation"])
             & (hue >= p["green_hue_range"][0]) & (hue < p["green_hue_range"][1]))

    # Smooth the yellow mask (open, then close) as in the old tool, stay within the plant
    if p["morph_size"] > 0:
        footprint = np.ones((p["morph_size"], p["morph_size"]), dtype=bool)
        yellow_opened = ndi.binary_opening(yellow, structure=footprint)
        yellow = ndi.binary_closing(yellow_opened, structure=footprint) & plant_mask

    # Keep green and yellow disjoint
    green = green & ~yellow

    # Cutoffs for the histograms in the plots
    cutoffs = {"hue": sorted({*p["yellow_hue_range"], *p["green_hue_range"]}),
               "saturation": [p["green_min_saturation"], p["yellow_min_saturation"]],
               "value": [p["min_value"]]}

    result = {"green_mask": green, "yellow_mask": yellow,
              "debug": {"features": features, "cutoffs": cutoffs}}

    return result
