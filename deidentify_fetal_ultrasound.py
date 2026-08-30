#!/usr/bin/env python3
"""Create a de-identified, fan-only copy of a fetal ultrasound dataset.

The source tree is never modified. Patient folders and frame names are
pseudonymized, JPEG metadata is removed by re-encoding, and only the detected
main ultrasound field is retained. Low-confidence cases are skipped and listed
for manual review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import secrets
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--secret-dir", required=True, type=Path)
    parser.add_argument("--pilot-per-layout", type=int, default=0)
    parser.add_argument("--max-layouts", type=int, default=0)
    parser.add_argument("--top-redact-frac", type=float, default=0.13)
    parser.add_argument("--left-bound-frac", type=float, default=0.10)
    parser.add_argument("--right-bound-frac", type=float, default=0.76)
    parser.add_argument("--bottom-bound-frac", type=float, default=0.88)
    parser.add_argument("--min-confidence", type=float, default=0.58)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--preserve-full-fan",
        action="store_true",
        help="Crop the complete detected scan window without masking or dense trimming",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def ensure_secret_key(secret_dir: Path) -> bytes:
    secret_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(secret_dir, 0o700)
    key_path = secret_dir / "pseudonym_hmac_key.bin"
    if not key_path.exists():
        key_path.write_bytes(secrets.token_bytes(32))
        os.chmod(key_path, 0o600)
    key = key_path.read_bytes()
    if len(key) < 32:
        raise RuntimeError("Pseudonym key is unexpectedly short")
    return key


def pseudonym(key: bytes, value: str, prefix: str) -> str:
    token = hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()[:16]
    return f"{prefix}_{token}"


def safe_rel_hash(path: Path) -> str:
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]


def collect_images(root: Path) -> list[Path]:
    return [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]


def select_pilot(paths: list[Path], per_layout: int, max_layouts: int) -> list[Path]:
    if per_layout <= 0:
        return paths
    grouped: dict[tuple[int, int], list[Path]] = defaultdict(list)
    for path in paths:
        try:
            with Image.open(path) as image:
                grouped[image.size].append(path)
        except Exception:
            continue
    ranked = sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True)
    if max_layouts > 0:
        ranked = ranked[:max_layouts]
    selected = []
    for _, layout_paths in ranked:
        if len(layout_paths) <= per_layout:
            selected.extend(layout_paths)
            continue
        positions = np.linspace(0, len(layout_paths) - 1, per_layout, dtype=int)
        selected.extend(layout_paths[int(index)] for index in positions)
    return selected


def odd_kernel(value: float, minimum: int = 3, maximum: int = 81) -> int:
    size = int(round(value))
    size = max(minimum, min(maximum, size))
    return size if size % 2 == 1 else size + 1


def largest_true_run(values: np.ndarray) -> tuple[int, int] | None:
    best = None
    start = None
    for index, value in enumerate(values.tolist() + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if best is None or index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    return best


def tighten_to_dense_field(rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Trim sparse text-only margins while preserving the textured scan field."""
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    positive = (gray > 10).astype(np.float32)

    col = positive.mean(axis=0)
    row = positive.mean(axis=1)
    col_window = max(3, int(round(width * 0.025)))
    row_window = max(3, int(round(height * 0.025)))
    col_smooth = np.convolve(col, np.ones(col_window) / col_window, mode="same")
    row_smooth = np.convolve(row, np.ones(row_window) / row_window, mode="same")
    col_run = largest_true_run(col_smooth >= 0.16)
    row_run = largest_true_run(row_smooth >= 0.16)
    if col_run is None or row_run is None:
        return rgb, (0, 0, width, height)

    x0, x1 = col_run
    y0, y1 = row_run
    margin_x = int(round(width * 0.015))
    margin_y = int(round(height * 0.015))
    x0 = max(0, x0 - margin_x)
    x1 = min(width, x1 + margin_x)
    y0 = max(0, y0 - margin_y)
    y1 = min(height, y1 + margin_y)
    # Refuse an implausibly aggressive trim.
    if (x1 - x0) < width * 0.45 or (y1 - y0) < height * 0.45:
        return rgb, (0, 0, width, height)
    return rgb[y0:y1, x0:x1], (x0, y0, x1, y1)


def detect_spectral_or_mmode(
    rgb: np.ndarray,
    left_bound_frac: float,
    right_bound_frac: float,
    bottom_bound_frac: float,
) -> tuple[bool, dict]:
    """Flag Doppler spectrum/M-mode frames that are not fan-only 2-D images."""
    height, width = rgb.shape[:2]
    x0 = int(round(width * left_bound_frac))
    x1 = int(round(width * right_bound_frac))
    y1 = int(round(height * bottom_bound_frac))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    roi = gray[:y1, x0:x1]
    if roi.size == 0:
        return False, {"spectral_long_horizontal_lines": 0}

    edges = cv2.Canny(roi, 45, 135)
    min_line = max(24, int(round(roi.shape[1] * 0.30)))
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=max(24, int(round(roi.shape[1] * 0.06))),
        minLineLength=min_line,
        maxLineGap=max(8, int(round(roi.shape[1] * 0.025))),
    )
    long_horizontal_lower = 0
    long_horizontal_all = 0
    if lines is not None:
        for line in lines[:, 0, :]:
            lx0, ly0, lx1, ly1 = map(int, line)
            length = float(np.hypot(lx1 - lx0, ly1 - ly0))
            angle = abs(float(np.degrees(np.arctan2(ly1 - ly0, lx1 - lx0))))
            angle = min(angle, abs(180.0 - angle))
            if length >= min_line and angle <= 8.0:
                long_horizontal_all += 1
                if max(ly0, ly1) >= roi.shape[0] * 0.46:
                    long_horizontal_lower += 1

    lower = roi[int(round(roi.shape[0] * 0.48)) :, :]
    lower_edges = edges[int(round(edges.shape[0] * 0.48)) :, :]
    lower_edge_density = float(np.mean(lower_edges > 0)) if lower_edges.size else 0.0
    active_columns = float(
        np.mean(np.mean(lower > 10, axis=0) > 0.06)
    ) if lower.size else 0.0

    # Some devices place a small 2-D fan above a spectral waveform without
    # prominent horizontal guide lines. Detect the vertical panel transition
    # from image statistics, using conservative conjunctions to avoid rejecting
    # ordinary dark 2-D fan margins.
    roi_height = roi.shape[0]
    upper_band = roi[int(roi_height * 0.18) : int(roi_height * 0.45)]
    mid_band = roi[int(roi_height * 0.45) : int(roi_height * 0.65)]
    # These fractions correspond approximately to 65-75% and 75-88% of the
    # full source frame because ``roi`` ends at the configured 88% boundary.
    lower_a = roi[int(roi_height * 0.74) : int(roi_height * 0.85)]
    lower_b = roi[int(roi_height * 0.85) :]

    def band_stats(band: np.ndarray) -> tuple[float, float, float]:
        if band.size == 0:
            return 0.0, 0.0, 0.0
        band_edges = cv2.Canny(band, 45, 135)
        return (
            float(np.mean(band)),
            float(np.mean(band > 10)),
            float(np.mean(band_edges > 0)),
        )

    upper_mean, upper_occ, upper_edge = band_stats(upper_band)
    mid_mean, mid_occ, mid_edge = band_stats(mid_band)
    lower_a_mean, lower_a_occ, lower_a_edge = band_stats(lower_a)
    lower_b_mean, lower_b_occ, lower_b_edge = band_stats(lower_b)
    mid_row_min = (
        float(np.min(np.mean(mid_band > 10, axis=1))) if mid_band.size else 1.0
    )
    stacked_black_waveform = bool(
        mid_row_min <= 0.035
        and lower_b_mean >= max(28.0, upper_mean * 1.45)
        and lower_b_edge >= 0.065
    )
    stacked_gray_waveform = bool(
        upper_mean >= 35.0
        and lower_a_mean <= upper_mean * 0.68
        and lower_a_occ >= 0.82
        and lower_a_edge <= 0.025
        and lower_b_edge >= 0.040
    )
    stacked_mid_waveform = bool(
        upper_mean >= 20.0
        and lower_a_mean >= upper_mean * 1.80
        and lower_a_edge >= 0.070
        and lower_b_mean <= upper_mean * 0.50
        and lower_b_edge <= 0.015
    )

    flagged = bool(
        (long_horizontal_lower >= 3 and active_columns >= 0.52)
        or (long_horizontal_lower >= 6)
        or stacked_black_waveform
        or stacked_gray_waveform
        or stacked_mid_waveform
    )
    return flagged, {
        "spectral_long_horizontal_lines": long_horizontal_all,
        "spectral_long_horizontal_lower": long_horizontal_lower,
        "spectral_lower_edge_density": round(lower_edge_density, 6),
        "spectral_active_columns": round(active_columns, 6),
        "spectral_upper_mean": round(upper_mean, 6),
        "spectral_mid_mean": round(mid_mean, 6),
        "spectral_mid_row_min": round(mid_row_min, 6),
        "spectral_lower_a_mean": round(lower_a_mean, 6),
        "spectral_lower_b_mean": round(lower_b_mean, 6),
        "spectral_upper_edge_density": round(upper_edge, 6),
        "spectral_mid_edge_density": round(mid_edge, 6),
        "spectral_lower_a_edge_density": round(lower_a_edge, 6),
        "spectral_lower_b_edge_density": round(lower_b_edge, 6),
        "spectral_stacked_black_waveform": stacked_black_waveform,
        "spectral_stacked_gray_waveform": stacked_gray_waveform,
        "spectral_stacked_mid_waveform": stacked_mid_waveform,
    }


def detect_multiwindow(
    rgb: np.ndarray,
    top_redact_frac: float,
    left_bound_frac: float,
    right_bound_frac: float,
    bottom_bound_frac: float,
) -> tuple[bool, dict]:
    """Flag frames containing two substantial side-by-side imaging fields."""
    height, width = rgb.shape[:2]
    x0 = int(round(width * left_bound_frac))
    x1 = int(round(width * right_bound_frac))
    y0 = int(round(height * top_redact_frac))
    y1 = int(round(height * bottom_bound_frac))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[y0:y1, x0:x1]
    if gray.size == 0:
        return False, {"multiwindow_candidate_count": 0}
    scale = min(gray.shape)
    blur_k = odd_kernel(scale / 55.0, maximum=41)
    binary = (cv2.GaussianBlur(gray, (blur_k, blur_k), 0) >= 8).astype(np.uint8) * 255
    kernel_k = odd_kernel(scale / 130.0, maximum=13)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_k, kernel_k))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fields = []
    roi_area = float(gray.shape[0] * gray.shape[1])
    for contour in contours:
        hull = cv2.convexHull(contour)
        area_ratio = cv2.contourArea(hull) / roi_area
        bx, by, bw, bh = cv2.boundingRect(hull)
        if area_ratio < 0.025 or bw / gray.shape[1] < 0.13 or bh / gray.shape[0] < 0.22:
            continue
        fields.append((area_ratio, bx, by, bw, bh))
    fields.sort(reverse=True)
    flagged = False
    if len(fields) >= 2:
        first, second = fields[0], fields[1]
        _, ax, ay, aw, ah = first
        _, bx, by, bw, bh = second
        center_gap = abs((ax + aw / 2.0) - (bx + bw / 2.0)) / gray.shape[1]
        overlap = max(0, min(ay + ah, by + bh) - max(ay, by))
        overlap_ratio = overlap / max(1, min(ah, bh))
        flagged = bool(center_gap >= 0.16 and overlap_ratio >= 0.45)
    # Side-by-side windows often have a near-empty vertical separator even
    # when UI borders connect both windows into one contour.
    occupancy = np.mean(gray > 8, axis=0)
    lo = int(round(gray.shape[1] * 0.25))
    hi = int(round(gray.shape[1] * 0.75))
    separator_occupancy = 1.0
    separator_position = -1.0
    if hi > lo:
        local_index = int(np.argmin(occupancy[lo:hi]))
        index = lo + local_index
        separator_occupancy = float(occupancy[index])
        separator_position = index / gray.shape[1]
        left_activity = float(np.mean(occupancy[: max(index - 2, 1)]))
        right_activity = float(np.mean(occupancy[min(index + 3, gray.shape[1] - 1) :]))
        if (
            separator_occupancy <= 0.08
            and left_activity >= 0.22
            and right_activity >= 0.22
        ):
            flagged = True
    return flagged, {
        "multiwindow_candidate_count": len(fields),
        "multiwindow_top_areas": [round(float(item[0]), 6) for item in fields[:3]],
        "multiwindow_separator_occupancy": round(separator_occupancy, 6),
        "multiwindow_separator_position": round(separator_position, 6),
    }


def detect_main_field(
    rgb: np.ndarray,
    top_redact_frac: float,
    left_bound_frac: float,
    right_bound_frac: float,
    bottom_bound_frac: float,
    preserve_full_fan: bool = False,
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, float, dict]:
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    safe_gray = gray.copy()
    top_cut = int(round(height * top_redact_frac))
    if preserve_full_fan:
        # Privacy text is in the hard-redacted top band. Search almost the full
        # remaining frame so the lateral fan edge is not lost. The right and
        # bottom limits are calibrated from the user-provided before/after pair.
        left_cut = 0
        right_cut = int(round(width * 0.935))
        bottom_cut = int(round(height * 0.934))
    else:
        left_cut = int(round(width * left_bound_frac))
        right_cut = int(round(width * right_bound_frac))
        bottom_cut = int(round(height * bottom_bound_frac))
    safe_gray[:top_cut, :] = 0
    safe_gray[:, :left_cut] = 0
    safe_gray[:, right_cut:] = 0
    safe_gray[bottom_cut:, :] = 0

    scale = min(width, height)
    blur_k = odd_kernel(scale / 45.0, maximum=61)
    opened_k = odd_kernel(scale / 150.0, maximum=15)
    # A restrained close avoids joining the 2-D fan to a Doppler waveform.
    close_k = odd_kernel(scale / 100.0, maximum=21)

    blurred = cv2.GaussianBlur(safe_gray, (blur_k, blur_k), 0)
    positive = blurred[blurred > 0]
    if positive.size == 0:
        return None, None, 0.0, {"reason": "all_black_after_top_redaction"}
    threshold = max(6, int(np.percentile(positive, 12) * 0.45))
    binary = (blurred >= threshold).astype(np.uint8) * 255

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (opened_k, opened_k)
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_k, close_k)
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    image_area = float(width * height)
    for contour in contours:
        hull = cv2.convexHull(contour)
        area = float(cv2.contourArea(hull))
        x, y, box_w, box_h = cv2.boundingRect(hull)
        area_ratio = area / image_area
        width_ratio = box_w / width
        height_ratio = box_h / height
        if area_ratio < 0.015 or width_ratio < 0.10 or height_ratio < 0.12:
            continue
        cx = (x + box_w / 2.0) / width
        cy = (y + box_h / 2.0) / height
        center_score = max(0.0, 1.0 - abs(cx - 0.46) / 0.65)
        upper_score = max(0.0, 1.0 - max(0.0, cy - 0.55) / 0.45)
        shape_score = min(1.0, width_ratio / 0.55) * min(1.0, height_ratio / 0.55)
        bottom_penalty = 1.2 if y / height > 0.52 else 0.0
        strip_penalty = 1.0 if width_ratio > 0.75 and height_ratio < 0.28 else 0.0
        score = (
            4.0 * min(area_ratio, 0.55)
            + 0.9 * center_score
            + 0.8 * upper_score
            + 0.8 * shape_score
            - bottom_penalty
            - strip_penalty
        )
        candidates.append((score, contour, hull, (x, y, box_w, box_h), area_ratio))

    if not candidates:
        return None, None, 0.0, {"reason": "no_plausible_field"}
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, contour, hull, raw_box, area_ratio = candidates[0]
    second_score = candidates[1][0] if len(candidates) > 1 else 0.0

    mask = np.zeros((height, width), dtype=np.uint8)
    # Fill the selected connected field itself. Using its convex hull would
    # retain disconnected UI text that happens to lie inside the hull.
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    dilate_k = odd_kernel(scale / 70.0, maximum=25)
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (dilate_k, dilate_k)
    )
    mask = cv2.dilate(mask, dilate_kernel, iterations=1)
    mask[:top_cut, :] = 0
    mask[:, :left_cut] = 0
    mask[:, right_cut:] = 0
    mask[bottom_cut:, :] = 0

    nonzero = cv2.findNonZero(mask)
    if nonzero is None:
        return None, None, 0.0, {"reason": "empty_final_mask"}
    x, y, box_w, box_h = cv2.boundingRect(nonzero)
    margin_x = int(round(width * (0.024 if preserve_full_fan else 0.008)))
    margin_y = int(round(height * (0.012 if preserve_full_fan else 0.008)))
    x0 = max(left_cut, x - margin_x)
    y0 = max(top_cut, y - margin_y)
    x1 = min(right_cut, x + box_w + margin_x)
    y1 = min(bottom_cut, y + box_h + margin_y)

    if preserve_full_fan:
        # Keep the source pixels within the complete scan-window box. Masking
        # and density trimming can erase dark but clinically valid fan edges.
        cropped = rgb[y0:y1, x0:x1].copy()
        dense_box = (0, 0, x1 - x0, y1 - y0)
    else:
        masked = rgb.copy()
        masked[mask == 0] = 0
        cropped = masked[y0:y1, x0:x1]
        cropped, dense_box = tighten_to_dense_field(cropped)
        dx0, dy0, dx1, dy1 = dense_box
        original_x0, original_y0 = x0, y0
        x0 = original_x0 + dx0
        y0 = original_y0 + dy0
        x1 = original_x0 + dx1
        y1 = original_y0 + dy1

    box_width_ratio = (x1 - x0) / width
    box_height_ratio = (y1 - y0) / height
    gap = max(0.0, min(1.0, (score - second_score) / max(abs(score), 1e-6)))
    geometry = min(
        1.0,
        area_ratio / 0.20,
        box_width_ratio / 0.45,
        box_height_ratio / 0.45,
    )
    confidence = float(0.72 * geometry + 0.28 * gap)
    details = {
        "reason": "ok",
        "score": round(float(score), 6),
        "second_score": round(float(second_score), 6),
        "area_ratio": round(float(area_ratio), 6),
        "box_width_ratio": round(float(box_width_ratio), 6),
        "box_height_ratio": round(float(box_height_ratio), 6),
        "top_redact_pixels": top_cut,
        "left_bound_pixels": left_cut,
        "right_bound_pixels": right_cut,
        "bottom_bound_pixels": bottom_cut,
        "raw_box": list(map(int, raw_box)),
        "dense_trim_box": list(map(int, dense_box)),
        "preserve_full_fan": bool(preserve_full_fan),
    }
    return cropped, (x0, y0, x1, y1), confidence, details


def infer_structure(root: Path, path: Path) -> tuple[str, str, str]:
    rel = path.relative_to(root)
    if len(rel.parts) < 4:
        raise ValueError("expected split/class/patient/image hierarchy")
    return rel.parts[0], rel.parts[1], rel.parts[2]


def save_rgb_jpeg(rgb: np.ndarray, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Constructing a new Image and omitting exif strips source metadata.
    Image.fromarray(rgb, mode="RGB").save(
        path, format="JPEG", quality=quality, optimize=True, exif=b""
    )


def make_contact_sheet(paths: list[Path], output: Path) -> None:
    selected = paths[:80]
    if not selected:
        return
    tile_w, tile_h, columns = 240, 190, 5
    rows = (len(selected) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, rows * tile_h), "white")
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(selected):
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((tile_w - 10, tile_h - 28), Image.LANCZOS)
        x = (index % columns) * tile_w
        y = (index // columns) * tile_h
        sheet.paste(image, (x + (tile_w - image.width) // 2, y + 22))
        draw.text((x + 5, y + 4), f"case {index + 1}", fill="black")
    sheet.save(output, quality=92)


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    if input_root == output_root or input_root in output_root.parents:
        raise RuntimeError("Output must not be the source directory or a child of it")
    if output_root.exists() and any(output_root.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Output directory is not empty: {output_root}")

    key = ensure_secret_key(args.secret_dir.resolve())
    all_paths = collect_images(input_root)
    paths = select_pilot(all_paths, args.pilot_per_layout, args.max_layouts)
    output_root.mkdir(parents=True, exist_ok=True)

    patient_frame_counters: Counter[tuple[str, str, str]] = Counter()
    public_rows = []
    private_rows = []
    written_paths = []
    status_counts = Counter()

    for source_path in paths:
        rel = source_path.relative_to(input_root)
        try:
            split, class_name, patient_name = infer_structure(input_root, source_path)
            patient_key = f"{class_name}/{patient_name}"
            patient_id = pseudonym(key, patient_key, "P")
            counter_key = (split, class_name, patient_id)
            patient_frame_counters[counter_key] += 1
            frame_no = patient_frame_counters[counter_key]

            bgr = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("cv2_imread_failed")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            is_spectral, spectral_details = detect_spectral_or_mmode(
                rgb,
                args.left_bound_frac,
                args.right_bound_frac,
                args.bottom_bound_frac,
            )
            if is_spectral:
                status = "review_non_2d"
                status_counts[status] += 1
                public_rows.append(
                    {
                        "source_path_hash": safe_rel_hash(rel),
                        "status": status,
                        "confidence": 0.0,
                        "output_relpath": "",
                        "reason": "spectral_or_mmode_detected",
                        **spectral_details,
                    }
                )
                private_rows.append(
                    {
                        "source_relpath": str(rel),
                        "patient_pseudonym": patient_id,
                        "status": status,
                        "confidence": 0.0,
                        "output_relpath": "",
                        "reason": "spectral_or_mmode_detected",
                    }
                )
                continue
            is_multiwindow, multiwindow_details = detect_multiwindow(
                rgb,
                args.top_redact_frac,
                args.left_bound_frac,
                args.right_bound_frac,
                args.bottom_bound_frac,
            )
            if is_multiwindow:
                status = "review_multiwindow"
                status_counts[status] += 1
                public_rows.append(
                    {
                        "source_path_hash": safe_rel_hash(rel),
                        "status": status,
                        "confidence": 0.0,
                        "output_relpath": "",
                        "reason": "multiple_imaging_fields_detected",
                        **spectral_details,
                        **multiwindow_details,
                    }
                )
                private_rows.append(
                    {
                        "source_relpath": str(rel),
                        "patient_pseudonym": patient_id,
                        "status": status,
                        "confidence": 0.0,
                        "output_relpath": "",
                        "reason": "multiple_imaging_fields_detected",
                    }
                )
                continue
            cropped, box, confidence, details = detect_main_field(
                rgb,
                args.top_redact_frac,
                args.left_bound_frac,
                args.right_bound_frac,
                args.bottom_bound_frac,
                args.preserve_full_fan,
            )
            if cropped is None or confidence < args.min_confidence:
                status = "review"
                status_counts[status] += 1
                public_rows.append(
                    {
                        "source_path_hash": safe_rel_hash(rel),
                        "status": status,
                        "confidence": round(float(confidence), 6),
                        "output_relpath": "",
                        **details,
                        **spectral_details,
                        **multiwindow_details,
                    }
                )
                private_rows.append(
                    {
                        "source_relpath": str(rel),
                        "patient_pseudonym": patient_id,
                        "status": status,
                        "confidence": round(float(confidence), 6),
                        "output_relpath": "",
                    }
                )
                continue

            out_rel = Path(split) / class_name / patient_id / f"frame_{frame_no:06d}.jpg"
            out_path = output_root / out_rel
            if out_path.exists() and not args.overwrite:
                raise FileExistsError(out_path)
            save_rgb_jpeg(cropped, out_path, args.jpeg_quality)
            written_paths.append(out_path)
            status_counts["written"] += 1
            public_rows.append(
                {
                    "source_path_hash": safe_rel_hash(rel),
                    "status": "written",
                    "confidence": round(float(confidence), 6),
                    "output_relpath": str(out_rel),
                    "crop_box": list(box) if box else None,
                    "output_width": int(cropped.shape[1]),
                    "output_height": int(cropped.shape[0]),
                    **details,
                    **spectral_details,
                    **multiwindow_details,
                }
            )
            private_rows.append(
                {
                    "source_relpath": str(rel),
                    "patient_pseudonym": patient_id,
                    "status": "written",
                    "confidence": round(float(confidence), 6),
                    "output_relpath": str(out_rel),
                }
            )
        except Exception as exc:
            status_counts["error"] += 1
            public_rows.append(
                {
                    "source_path_hash": safe_rel_hash(rel),
                    "status": "error",
                    "confidence": 0.0,
                    "output_relpath": "",
                    "reason": type(exc).__name__,
                }
            )
            private_rows.append(
                {
                    "source_relpath": str(rel),
                    "patient_pseudonym": "",
                    "status": "error",
                    "confidence": 0.0,
                    "output_relpath": "",
                    "reason": repr(exc),
                }
            )

    public_csv = output_root / "deidentification_audit.csv"
    fieldnames = sorted({key for row in public_rows for key in row})
    with public_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(public_rows)

    private_csv = args.secret_dir.resolve() / "private_path_mapping.csv"
    private_fields = sorted({key for row in private_rows for key in row})
    with private_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=private_fields)
        writer.writeheader()
        writer.writerows(private_rows)
    os.chmod(private_csv, 0o600)

    make_contact_sheet(written_paths, output_root / "deidentified_contact_sheet.jpg")
    report = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "source_image_count": len(all_paths),
        "selected_image_count": len(paths),
        "status_counts": dict(status_counts),
        "top_redact_frac": args.top_redact_frac,
        "left_bound_frac": args.left_bound_frac,
        "right_bound_frac": args.right_bound_frac,
        "bottom_bound_frac": args.bottom_bound_frac,
        "min_confidence": args.min_confidence,
        "pilot_per_layout": args.pilot_per_layout,
        "max_layouts": args.max_layouts,
        "source_modified": False,
        "filenames_pseudonymized": True,
        "metadata_reencoded": True,
        "preserve_full_fan": bool(args.preserve_full_fan),
    }
    (output_root / "deidentification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
