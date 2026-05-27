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


def _edge_strength_score(grad: np.ndarray, quad: np.ndarray, thickness: int = 8) -> float:
    """Mean gradient magnitude along the quad's border, normalised to 0..1.

    The real LCD/bezel transition has a non-trivial gradient; a "phantom" quad
    that just traces the image frame (no actual content boundary there) scores
    near zero. This is the discriminator that lets us drop the heuristic
    92%-area rejection — real LCDs that fill almost the whole frame still
    have a real edge, false detections of "the frame itself" don't.
    """
    h, w = grad.shape
    m = np.zeros((h, w), dtype=np.uint8)
    pts = quad.reshape(-1, 2).astype(np.int32)
    cv2.polylines(m, [pts], True, 255, thickness)
    if not m.any():
        return 0.0
    selection = grad[m > 0]
    if selection.size == 0:
        return 0.0
    norm = float(np.percentile(grad, 95)) + 1e-3
    return float(min(1.0, selection.mean() / norm))


def _is_frame_quad(quad: np.ndarray, frame_shape: tuple[int, int], tol_ratio: float = 0.015) -> bool:
    """True if the quad just traces the image frame itself.

    Reject those: a real LCD might fill the frame, but its corners won't be
    pinned to (0,0)/(W,0)/(W,H)/(0,H) exactly — there is always a tiny
    perspective offset or bezel margin.
    """
    h, w = frame_shape
    tol = tol_ratio * max(h, w)
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    quad_pts = quad.reshape(-1, 2).astype(np.float32)
    matched = 0
    for corner in corners:
        dists = np.linalg.norm(quad_pts - corner, axis=1)
        if dists.min() < tol:
            matched += 1
    return matched >= 3


def _bright_content_mask(value_channel: np.ndarray, percentile: float = 92.0) -> np.ndarray:
    """Cleaned binary mask of the brightest on-screen content.

    Adaptive threshold (a high percentile, dropped if it lands in the clip
    zone) followed by an opening to kill speckle and a connected-component
    size filter to drop isolated specular highlights / indicator LEDs. Shared
    between `_ui_bright_quad` (bounding rect) and the coverage term in
    `_find_screen_quad` (which fraction of all on-screen content a candidate
    contains), so both reason about the same definition of "content".
    """
    h, w = value_channel.shape
    t = int(np.percentile(value_channel, percentile))
    if t >= 250:
        t = int(np.percentile(value_channel, 80))
    mask = (value_channel > t).astype(np.uint8) * 255
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    min_cc = max(50, int(h * w * 1e-5))
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_cc:
            keep[labels == i] = 255
    return keep


def _content_coverage(mask_bright: np.ndarray, quad: np.ndarray, total_bright: int) -> float:
    """Fraction of all bright-content pixels that fall inside the quad.

    UI content lives *on* the screen, so the true screen quad contains
    essentially all of it (coverage ≈ 1). A crisp bright sub-rectangle (a
    button, a white card, one panel of a multi-panel display) contains only
    part of the content and scores lower — that's what stops the detector
    locking onto a high-contrast sub-element instead of the whole panel.
    """
    if total_bright <= 0:
        return 0.0
    h, w = mask_bright.shape
    qm = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(qm, quad.astype(np.int32), 255)
    inside = int(np.count_nonzero(cv2.bitwise_and(mask_bright, qm)))
    return inside / float(total_bright)


def _ui_bright_quad(value_channel: np.ndarray, percentile: float = 92.0) -> np.ndarray | None:
    """Quad from the rotated bounding rectangle of bright UI elements.

    For LCDs displaying any content there is *something* on the panel brighter
    than its surroundings — icons, text, status bars, even backlight bleed.
    The bounding rotated rectangle of those bright pixels closely tracks the
    LCD content area, independent of bezel colour and background clutter.
    Where the existing brightness/darkness segmentation falls apart (dark UI
    + non-black bezel + textured background) this strategy still recovers
    the correct LCD outline.
    """
    h, w = value_channel.shape
    keep = _bright_content_mask(value_channel, percentile)
    if not keep.any():
        return None
    ys, xs = np.where(keep > 0)
    if ys.size < 64:
        return None
    points = np.stack([xs, ys], axis=1).astype(np.float32)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(points)
    if rw < 1 or rh < 1:
        return None
    box = cv2.boxPoints(((cx, cy), (rw, rh), angle))
    box[:, 0] = np.clip(box[:, 0], 0, w - 1)
    box[:, 1] = np.clip(box[:, 1], 0, h - 1)
    return box.astype(np.float32)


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

    Generates candidates from five sources:
      - Canny edge contours (works when the bezel has clean edges)
      - OTSU "bright" mask on HSV-Value channel (catches coloured content
        like a blue patch that grayscale luminance would drop)
      - OTSU "dark" mask (off / dark-content LCD against brighter surroundings)
      - "Black bezel hole" mask — bright region enclosed by black on all sides
      - "UI-bright rotated bounding rectangle" — the rotated bbox of the
        brightest UI elements; the strategy of last resort that still works
        on dark/black-base LCDs with non-black bezels (where every
        brightness-vs-darkness segmentation fails).
    Then scores each candidate by aspect + boundary edge strength + area, and
    returns the winner. The `_edge_strength_score` discriminator replaces the
    old hard "area > 92%" rejection: real LCDs that genuinely fill the frame
    have a real bezel edge, false "frame itself" detections do not.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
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

    sx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(sx, sy)

    # Shared "bright content" mask drives the coverage term below: how much of
    # all the on-screen content a candidate contains.
    content_mask = _bright_content_mask(smooth_v)
    total_bright = int(np.count_nonzero(content_mask))

    min_area = w * h * min_area_ratio
    frame_area = float(w * h)
    # Coverage is only meaningful when there is enough bright content to
    # measure. On a near-black scene (powered-off panel against a textured
    # surface) there is none, so we fall back to the geometry-only score.
    use_coverage = total_bright >= 0.005 * frame_area

    pool: list[tuple[float, np.ndarray]] = []
    pool.extend(_candidates_from_mask(edges, min_area))
    pool.extend(_candidates_from_mask(bright, min_area))
    pool.extend(_candidates_from_mask(dark, min_area))
    pool.extend(_candidates_from_mask(bezel_hole, min_area))

    ui_quad = _ui_bright_quad(smooth_v)
    if ui_quad is not None:
        ui_area = float(cv2.contourArea(ui_quad.astype(np.float32)))
        if ui_area >= min_area:
            pool.append((ui_area, ui_quad))

    if not pool:
        return None

    def score(item: tuple[float, np.ndarray]) -> float:
        area, quad = item
        area_ratio = area / frame_area
        if _is_frame_quad(quad, (h, w)):
            return -1.0
        aspect = _aspect_score(quad)
        edge = _edge_strength_score(grad, quad)
        if use_coverage:
            # Coverage dominates: the screen is whatever rectangle contains
            # essentially ALL the on-screen content, not the crispest bright
            # sub-rectangle. Without this, a high-contrast white card or one
            # panel of a multi-panel dashboard (sharp edges, perfect aspect)
            # out-scores the full panel it sits on.
            coverage = _content_coverage(content_mask, quad, total_bright)
            return (
                0.15 * aspect
                + 0.15 * edge
                + 0.30 * min(area_ratio, 0.90)
                + 0.40 * coverage
            )
        # Geometry-only fallback for content-less (near-black) scenes.
        return 0.30 * aspect + 0.35 * edge + 0.35 * min(area_ratio, 0.90)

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
        # Refuse to "detect" on a blanked sensor — without this guard a
        # shuttered / capped camera's near-black noise still produces
        # garbage quads (the masks find a contour somewhere in the noise),
        # and the caller gets back a fake corners-on-darkness result. An
        # explicit error is the only honest response.
        if frame_looks_blanked(frame):
            raise DetectionError(
                "frame appears blanked (shutter / lens cap / no signal); "
                "no quadrilateral can be detected on a sensor with no scene"
            )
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


def frame_looks_blanked(
    frame: np.ndarray, max_mean: float = 50.0, max_std: float = 5.0
) -> bool:
    """True if the frame appears to be from a blanked sensor.

    A capped, shuttered, or unpowered camera delivers a near-uniform dim
    frame. The discriminator is std: even a very dark scene with real
    content has std > 5 once the camera amplifies it; a blanked sensor
    sits at sensor-noise level (std 1-3 with a dim baseline that varies
    by camera, often around 15-25 thanks to dark-current offset). The
    `max_mean` cap is a sanity check so a uniform white card (std small,
    mean high) isn't called blanked.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.std()) < max_std and float(gray.mean()) < max_mean


def score_screen(frame: np.ndarray, min_area_ratio: float = 0.05) -> float:
    """Return a 0..1 score for how likely the frame contains an LCD screen.

    Higher is more likely. Used by auto-camera-selection to pick the best
    camera when several USB cameras are available.

    The score combines:
      - detected quad area / frame area (more screen-like if it dominates)
      - mean brightness inside the quad (LCDs are usually brighter than bezels)
    Returns 0.0 if no quadrilateral is found or the frame is blanked (a
    shuttered / capped camera shouldn't beat a working one just because its
    "LCD" happens to cover the whole frame).
    """
    if frame_looks_blanked(frame):
        return 0.0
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
