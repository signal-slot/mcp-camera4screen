"""Detect a quadrilateral LCD region in a camera frame and rectify it.

The screen is taken to be the largest 4-sided convex contour in the frame
(unless the caller passes explicit corners). We then apply a perspective
transform — a superset of affine, needed because off-axis viewing creates
keystoning that pure affine cannot undo — to obtain a front-on image.

Callers can pass tuning knobs (manual_corners, rotation, margin, flip,
output_width/height) so a human watching the preview can iteratively
direct the generative AI to dial in the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


class DetectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Detection:
    corners: np.ndarray  # shape (4, 2), float32, ordered TL, TR, BR, BL
    warped: np.ndarray  # rectified BGR image
    output_size: tuple[int, int]  # (width, height)
    source: str  # "auto" | "manual"


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).flatten()
    ordered[0] = pts[np.argmin(s)]  # TL
    ordered[2] = pts[np.argmax(s)]  # BR
    ordered[1] = pts[np.argmin(d)]  # TR
    ordered[3] = pts[np.argmax(d)]  # BL
    return ordered


def _output_size(corners: np.ndarray) -> tuple[int, int]:
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    return max(width, 1), max(height, 1)


def _quads_from_contour(c: np.ndarray) -> list[np.ndarray]:
    """Return up to two 4-vertex convex polygons: one from the raw contour
    (preserves perspective on clean rectangles) and one from the convex hull
    (fills in concavities like a dark patch inside an otherwise-bright LCD).
    The caller picks among them via scoring.
    """
    quads: list[np.ndarray] = []
    for target in (c, cv2.convexHull(c)):
        peri = cv2.arcLength(target, True)
        for eps_factor in (0.02, 0.03, 0.05, 0.08, 0.12, 0.18):
            approx = cv2.approxPolyDP(target, eps_factor * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quads.append(approx)
                break
    return quads


def _candidates_from_mask(
    mask: np.ndarray, min_area: float
) -> list[tuple[float, np.ndarray]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: list[tuple[float, np.ndarray]] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        for quad in _quads_from_contour(c):
            # Use the quad's own area for ranking — the hull-based quad is
            # typically larger than the source contour and that's exactly the
            # signal we want.
            quad_area = float(cv2.contourArea(quad))
            out.append((quad_area, quad))
    return out


_COMMON_LCD_ASPECTS = (16 / 9, 16 / 10, 4 / 3, 5 / 4, 5 / 3, 3 / 2, 21 / 9)


def _aspect_score(quad: np.ndarray) -> float:
    """0..1 score for how close the quad's aspect ratio is to a common LCD ratio."""
    pts = quad.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    tl, br = pts[s.argmin()], pts[s.argmax()]
    d = (pts - pts.mean(axis=0))
    angles = np.arctan2(d[:, 1], d[:, 0])
    order = np.argsort(angles)
    ordered = pts[order]
    side1 = np.linalg.norm(ordered[1] - ordered[0])
    side2 = np.linalg.norm(ordered[2] - ordered[1])
    side3 = np.linalg.norm(ordered[3] - ordered[2])
    side4 = np.linalg.norm(ordered[0] - ordered[3])
    width = (side1 + side3) / 2
    height = (side2 + side4) / 2
    if width < 1 or height < 1:
        return 0.0
    ratio = max(width, height) / min(width, height)
    best = min(abs(ratio - r) / r for r in _COMMON_LCD_ASPECTS)
    return float(max(0.0, 1.0 - best))


def _interior_uniformity(gray: np.ndarray, quad: np.ndarray) -> float:
    """0..1 score: 1 = perfectly uniform inside the quad. LCDs (on or off)
    have a more uniform interior than the cluttered dev-board surroundings."""
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    mean, std = cv2.meanStdDev(gray, mask=mask)
    s = float(std[0, 0])
    return float(max(0.0, 1.0 - s / 80.0))


def _bezel_hole_mask(value_channel: np.ndarray, dark_thresh: int = 50) -> np.ndarray:
    """Return a mask of regions enclosed by a dark (assumed-black) bezel.

    The LCD module's bezel is almost always black, so any large bright region
    completely surrounded by very dark pixels is, by hypothesis, the LCD
    display area. We compute that mask by flood-filling from the frame edges
    inwards on the dark mask — anything the flood can't reach is "enclosed",
    i.e. a hole in the dark frame. That hole is the LCD.
    """
    h, w = value_channel.shape
    dark = (value_channel < dark_thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Make a border of dark to prevent flood from spilling beyond the frame.
    # Pad with dark so the flood-fill seed (0,0) starts on a dark pixel
    # regardless of the actual frame contents.
    bordered = cv2.copyMakeBorder(dark, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    flood = bordered.copy()
    cv2.floodFill(flood, None, (0, 0), 128)
    # Pixels still at 0 are bright pixels that the flood could not reach from
    # outside — they are enclosed by dark on every side.
    enclosed = (flood == 0).astype(np.uint8) * 255
    return enclosed[1:-1, 1:-1]


def _find_screen_quad(frame: np.ndarray, min_area_ratio: float) -> np.ndarray | None:
    """Find the LCD-likeliest 4-vertex convex quad.

    Generates candidates from four sources:
      - Canny edge contours (works when the bezel has clean edges)
      - OTSU "bright" mask on HSV-Value channel (catches coloured content
        like a blue patch that grayscale luminance would drop)
      - OTSU "dark" mask (off / dark-content LCD against brighter surroundings)
      - "Black bezel hole" mask — any bright region enclosed by black on all
        sides (the LCD is, by assumption, framed by a black bezel)
    Then scores each candidate by area + aspect-ratio plausibility + interior
    uniformity, and returns the winner.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # V channel is max(R,G,B); coloured content (e.g. saturated blue) keeps a
    # high value here even when grayscale luminance would be modest.
    value = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2]
    smooth_v = cv2.bilateralFilter(value, d=7, sigmaColor=50, sigmaSpace=50)
    smooth = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)

    med = float(np.median(smooth))
    lo = int(max(0, 0.66 * med))
    hi = int(min(255, 1.33 * med))
    edges = cv2.Canny(smooth, lo, hi)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    _, bright = cv2.threshold(smooth_v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel, iterations=3)
    dark = cv2.bitwise_not(bright)
    bezel_hole = _bezel_hole_mask(smooth_v)

    min_area = w * h * min_area_ratio
    frame_area = float(w * h)
    pool: list[tuple[float, np.ndarray]] = []
    pool.extend(_candidates_from_mask(edges, min_area))
    pool.extend(_candidates_from_mask(bright, min_area))
    pool.extend(_candidates_from_mask(dark, min_area))
    pool.extend(_candidates_from_mask(bezel_hole, min_area))

    if not pool:
        return None

    def score(item: tuple[float, np.ndarray]) -> float:
        area, quad = item
        area_ratio = area / frame_area
        # Reject near-full-frame quads — those are almost always the whole
        # background, not an LCD.
        if area_ratio > 0.92:
            return -1.0
        aspect = _aspect_score(quad)
        # Uniformity is measured on the V (max channel) plane rather than
        # grayscale luminance, so a colourful LCD (red/magenta/yellow stripes)
        # still scores as uniform — all fully-saturated colours have V≈255.
        # Weight kept low because a colour-test pattern has genuinely
        # variable interior — penalising that would make the detector prefer
        # a tight crop on the uniform sub-region.
        uniformity = _interior_uniformity(smooth_v, quad)
        # Bias the blend toward area: the LCD is the largest LCD-shaped
        # bright thing in the frame, so a candidate that covers more of it
        # is almost always the right answer.
        return 0.35 * aspect + 0.20 * uniformity + 0.45 * min(area_ratio, 0.85)

    scored = [(score(item), item[1]) for item in pool]
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_quad = scored[0]
    if best_score <= 0:
        return None
    return best_quad


def _apply_margin(corners: np.ndarray, margin_ratio: float) -> np.ndarray:
    """Shrink (positive) or expand (negative) the quad toward its centroid."""
    if margin_ratio == 0:
        return corners
    center = corners.mean(axis=0)
    factor = 1.0 - float(margin_ratio)
    return (center + (corners - center) * factor).astype(np.float32)


def _rotate(image: np.ndarray, degrees: int) -> np.ndarray:
    deg = degrees % 360
    if deg == 0:
        return image
    if deg == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -deg, 1.0)
    return cv2.warpAffine(image, matrix, (w, h))


def detect_screen(
    frame: np.ndarray,
    min_area_ratio: float = 0.05,
    output_width: int | None = None,
    output_height: int | None = None,
    manual_corners: Sequence[Sequence[float]] | None = None,
    margin_ratio: float = 0.0,
    rotation_degrees: int = 0,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> Detection:
    """Detect (or accept) the screen quad and return the rectified image.

    All tuning parameters are exposed so a human watching the live preview
    can ask the AI to iterate on the result.

    Raises DetectionError when auto-detection fails.
    """
    if manual_corners is not None:
        pts = np.asarray(manual_corners, dtype=np.float32)
        if pts.shape != (4, 2):
            raise DetectionError("manual_corners must be a 4x2 array of [x, y] points")
        corners = _order_corners(pts)
        source = "manual"
    else:
        quad = _find_screen_quad(frame, min_area_ratio)
        if quad is None:
            raise DetectionError(
                "no quadrilateral screen region found "
                "(try framing the LCD so it dominates the view, increase lighting, "
                "or pass manual_corners)"
            )
        corners = _order_corners(quad)
        source = "auto"

    corners = _apply_margin(corners, margin_ratio)

    out_w, out_h = _output_size(corners)
    if output_width and output_height:
        out_w, out_h = output_width, output_height
    elif output_width:
        out_h = int(out_h * (output_width / max(out_w, 1)))
        out_w = output_width
    elif output_height:
        out_w = int(out_w * (output_height / max(out_h, 1)))
        out_h = output_height

    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(frame, matrix, (out_w, out_h))

    if flip_horizontal:
        warped = cv2.flip(warped, 1)
    if flip_vertical:
        warped = cv2.flip(warped, 0)
    warped = _rotate(warped, rotation_degrees)

    return Detection(
        corners=corners,
        warped=warped,
        output_size=(warped.shape[1], warped.shape[0]),
        source=source,
    )


def score_screen(frame: np.ndarray, min_area_ratio: float = 0.05) -> float:
    """Return a 0..1 score for how likely the frame contains an LCD screen.

    Higher is more likely. Used by auto-camera-selection to pick the best
    camera when several USB cameras are available.

    The score combines:
      - detected quad area / frame area (more screen-like if it dominates)
      - mean brightness inside the quad (LCDs are usually brighter than bezels)
    Returns 0.0 if no quadrilateral is found.
    """
    quad = _find_screen_quad(frame, min_area_ratio)
    if quad is None:
        return 0.0
    h, w = frame.shape[:2]
    frame_area = float(max(w * h, 1))
    quad_area = float(cv2.contourArea(quad))
    area_ratio = min(quad_area / frame_area, 1.0)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_inside = float(cv2.mean(gray, mask=mask)[0]) / 255.0
    return float(0.7 * area_ratio + 0.3 * mean_inside)


def annotate(frame: np.ndarray, detection: Detection) -> np.ndarray:
    """Draw the detected corners on a copy of the source frame for debugging."""
    out = frame.copy()
    pts = detection.corners.astype(np.int32)
    color = (0, 255, 0) if detection.source == "auto" else (255, 0, 255)
    cv2.polylines(out, [pts], isClosed=True, color=color, thickness=3)
    labels = ("TL", "TR", "BR", "BL")
    for (x, y), label in zip(pts, labels):
        cv2.circle(out, (int(x), int(y)), 8, (0, 0, 255), -1)
        cv2.putText(
            out,
            label,
            (int(x) + 10, int(y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out
