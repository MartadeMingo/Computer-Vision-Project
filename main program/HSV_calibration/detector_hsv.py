import cv2
import numpy as np

# Default HSV ranges (H: 0-179).
# These are only used if no calibrated ranges are provided.
# The keys are the color names shown on screen, so they stay in Spanish.
DEFAULT_RANGES = {
    "rosa": [((164, 73, 147), (175, 167, 255))],
    "azul": [((94, 95, 101), (107, 187, 199))],
    "morado": [((125, 50, 50), (160, 255, 255))],
    "amarillo": [((23, 47, 136), (35, 139, 250))]
}

# Colors used to draw the detected markers (BGR).
COLORS_BGR = {
    "rosa": (180, 105, 255),
    "azul": (255, 0, 0),
    "morado": (255, 0, 255),
    "amarillo": (0, 255, 255)
}

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
MIN_AREA = 150


def color_mask(hsv, name, ranges):
    """Create a binary mask for a color, combining multiple intervals if necessary."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for lo, hi in ranges:
        mask = cv2.bitwise_or(
            mask,
            cv2.inRange(hsv, np.array(lo), np.array(hi))
        )

    # Opening removes small noise; closing fills holes inside the marker.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)

    return mask


def largest_centroid(mask):
    """Return the centroid of the largest contour, or None if no marker is found."""
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = [
        c for c in contours
        if cv2.contourArea(c) > MIN_AREA
    ]

    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    m = cv2.moments(c)

    if m["m00"] == 0:
        return None

    return (
        int(m["m10"] / m["m00"]),
        int(m["m01"] / m["m00"])
    )


def prepare_ranges(color_ranges):
    """Convert calibrated ranges into the format expected by the detector."""
    ranges = {}

    for name, value in color_ranges.items():
        # main.py provides a single pair: (lower, upper).
        # The detector internally uses a list of pairs.
        if (
            isinstance(value, (tuple, list))
            and len(value) == 2
            and len(value[0]) == 3
            and len(value[1]) == 3
            and all(np.isscalar(x) for x in value[0])
            and all(np.isscalar(x) for x in value[1])
        ):
            ranges[name] = [value]

        else:
            # Also allow a list of multiple (lower, upper) pairs.
            ranges[name] = value

    return ranges


def detect_markers(frame, color_ranges=None):
    """
    Detect all available markers.

    Returns:
        centers: {color: (x, y) or None}
        masks: {color: binary mask}
    """
    blur = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # Use calibrated ranges when provided.
    if color_ranges is None:
        current_ranges = DEFAULT_RANGES
    else:
        current_ranges = prepare_ranges(color_ranges)

    centers = {}
    masks = {}

    for name, ranges in current_ranges.items():
        masks[name] = color_mask(hsv, name, ranges)
        centers[name] = largest_centroid(masks[name])

    return centers, masks


def draw_markers(frame, centers):
    """Draw detected markers and their names."""
    for name, point in centers.items():
        if point is not None:
            color = COLORS_BGR[name]

            cv2.circle(frame, point, 10, color, 2)

            # The label shown on screen stays in Spanish.
            cv2.putText(
                frame,
                name,
                (point[0] + 12, point[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )