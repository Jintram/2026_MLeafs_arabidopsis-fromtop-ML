
"""Classification of plant pixels into green (healthy) and yellow (chlorotic), using HSV cutoffs."""

################################################################################
# %% Libraries

import numpy as np
import scipy.ndimage as ndi
import skimage as sk

################################################################################
# %% HSV-based classifier


def convert_rgb_to_hsv(img_rgb):
    """Convert an RGB image to hue (deg, 0-360), saturation (0-1) and value (0-255)."""

    # skimage returns all channels in 0-1
    img_hsv = sk.color.rgb2hsv(img_rgb[..., :3])

    # Rescale hue and value to degrees and 8-bit units
    hue = img_hsv[..., 0] * 360
    saturation = img_hsv[..., 1]
    value = img_hsv[..., 2] * 255

    return hue, saturation, value


def classify_hsv(img_rgb, plant_mask,
                 yellow_hue_range=(52, 72), green_hue_range=(72, 142),
                 yellow_min_saturation=0.33, green_min_saturation=0.33,
                 min_value=25, morph_size=3):
    """Split plant pixels into green / yellow masks using hue, saturation and value cutoffs.

    Defaults come from the old Digital_phenotyper (OpenCV units H 0-180, S/V 0-255):
    YELLOW H 26-35, S >= 85, V >= 25; GREEN H 36-70, S >= 50, V >= 25, but its GREEN
    lower bound was never used, so green effectively needed S >= 85 (0.33).
    Hue ranges are in degrees (OpenCV H x 2), [low, high), so OpenCV H 35 (70-72 deg)
    is still yellow. `morph_size` is the side of the square used to open/close the
    yellow mask (0 = off); the old tool used 10 on a blurred image, on unblurred
    pixels 10 removes ~all yellow, 3 only removes isolated pixels.
    """

    # Convert to HSV
    hue, saturation, value = convert_rgb_to_hsv(img_rgb)
    # plt.hist(hue[plant_mask], bins=180)  # debug

    # Apply the cutoffs within the plant
    bright_enough = plant_mask & (value >= min_value)
    yellow = (bright_enough & (saturation >= yellow_min_saturation)
              & (hue >= yellow_hue_range[0]) & (hue < yellow_hue_range[1]))
    green = (bright_enough & (saturation >= green_min_saturation)
             & (hue >= green_hue_range[0]) & (hue < green_hue_range[1]))

    # Smooth the yellow mask (open, then close) as in the old tool, stay within the plant
    if morph_size > 0:
        footprint = np.ones((morph_size, morph_size), dtype=bool)
        yellow_opened = ndi.binary_opening(yellow, structure=footprint)
        yellow = ndi.binary_closing(yellow_opened, structure=footprint) & plant_mask

    # Keep green and yellow disjoint
    green = green & ~yellow

    result = {"green_mask": green, "yellow_mask": yellow}

    return result
