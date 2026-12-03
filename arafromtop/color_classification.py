
"""Classification of plant pixels into green (healthy) and yellow (chlorotic), using HSV cutoffs."""

################################################################################
# %% Libraries

import numpy as np
import scipy.ndimage as ndi
import skimage as sk

################################################################################
# %% HSV-based classifier

def classify_hsv(img_rgb, plant_mask, config4):
    """Split plant pixels into green / yellow by HSV cutoffs; returns (mask_green, mask_yellow).

    Cutoffs are taken from config4 (yellow_hue_range, green_hue_range,
    yellow_min_saturation, green_min_saturation, min_value, morph_size).

    Old defaults, converted from the Digital_phenotyper:
    yellow_hue_range=(52, 72), green_hue_range=(72, 142),
    yellow_min_saturation=0.33, green_min_saturation=0.33,
    min_value=25, morph_size=3

    From the old Digital_phenotyper (OpenCV units H 0-180, S/V 0-255):
    YELLOW H 26-35, S >= 85, V >= 25; GREEN H 36-70, S >= 50, V >= 25, but its GREEN
    lower bound was never used, so green effectively needed S >= 85 (0.33).
    Hue ranges are in degrees (OpenCV H x 2), [low, high), so OpenCV H 35 (70-72 deg)
    is still yellow. `morph_size` is the side of the square used to open/close the
    yellow mask (0 = off); the old tool used 10 on a blurred image, on unblurred
    pixels 10 removes ~all yellow, 3 only removes isolated pixels.
    """

    # Cutoffs are determined in config
    yellow_hue_range = config4.yellow_hue_range
    green_hue_range = config4.green_hue_range
    yellow_min_saturation = config4.yellow_min_saturation
    green_min_saturation = config4.green_min_saturation
    min_value = config4.min_value
    morph_size = config4.morph_size

    # Convert to HSV
    img_hsv = sk.color.rgb2hsv(img_rgb[..., :3])
        # scaled 0..1, to comply with inputs:
        # hue * 360, saturation, value * 255
        # _ = plt.hist(img_hsv[:,:,0][plant_mask], bins=180)  # debug
        # sk.color.rgb2hsv(np.array([113, 80, 51])) * [360, 1, 255]  # debug, single pixel

    # Apply the cutoffs within the plant
    mask_yellow = (
        (plant_mask) &
        (img_hsv[:,:,2] >= min_value/255) &
        (img_hsv[:,:,1] >= yellow_min_saturation) &
        (img_hsv[:,:,0] >= yellow_hue_range[0]/360) & (img_hsv[:,:,0] < yellow_hue_range[1]/360)
    )
    mask_green = (
        (plant_mask) &
        (img_hsv[:,:,2] >= min_value/255) &
        (img_hsv[:,:,1] >= green_min_saturation) &
        (img_hsv[:,:,0] >= green_hue_range[0]/360) & (img_hsv[:,:,0] < green_hue_range[1]/360)
    )

    # Smooth the yellow mask (open, then close)
    if morph_size > 0:
        footprint = np.ones((morph_size, morph_size), dtype=bool)
        mask_yellow_morph = ndi.binary_opening(mask_yellow, structure=footprint)
        mask_yellow_morph = ndi.binary_closing(mask_yellow_morph, structure=footprint)
    else:
        mask_yellow_morph = mask_yellow

    # Final mask; green & yellow disjoint, within plant
    mask_yellow_final = mask_yellow_morph & plant_mask
    mask_green_final  = mask_green & ~mask_yellow_final & plant_mask

    return mask_green_final, mask_yellow_final
