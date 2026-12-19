"""Detect an 8x8 chessboard from its regularly spaced grid lines.

The detector deliberately ignores pieces, so it works after a game has started.
The gradient/peak approach is derived from tensorflow_chessbot's
``chessboard_finder.py`` (MIT).
"""

import cv2 as cv
import numpy as np


def _nonmax(values, radius=5):
    result = values.copy()
    for index, value in enumerate(values):
        left = np.max(values[max(0, index - radius):index], initial=0)
        right = np.max(values[index + 1:min(len(values), index + radius + 1)], initial=0)
        if value < left or value <= right:
            result[index] = 0
    return result


def _sequences(peaks, tolerance=5):
    found = []
    for first_index in range(len(peaks) - 1):
        for second_index in range(first_index + 1, len(peaks)):
            step = peaks[second_index] - peaks[first_index]
            if step < tolerance:
                continue
            sequence = [peaks[first_index], peaks[second_index]]
            target = sequence[-1] + step
            while True:
                nearest = min(peaks, key=lambda point: abs(point - target))
                if abs(nearest - target) >= tolerance or nearest <= sequence[-1]:
                    break
                sequence.append(nearest)
                target = sequence[-1] + step
            if len(sequence) >= 7 and sequence not in found:
                found.append(sequence)
    return found


def _ranked_lines(response):
    suppressed = _nonmax(response)
    maximum = float(np.max(suppressed, initial=0))
    if maximum <= 0:
        return []
    peaks = np.flatnonzero(suppressed >= maximum * 0.2).tolist()
    candidates = []
    for sequence in _sequences(peaks):
        strength = float(np.mean([suppressed[position] / maximum for position in sequence]))
        candidates.append((strength, sequence))
    candidates.sort(reverse=True)
    return [sequence for _, sequence in candidates[:8]]


def _checker_score(gray, box):
    x0, y0, x1, y1 = box
    if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0]:
        return -1e9
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return -1e9
    small = cv.resize(crop, (64, 64), interpolation=cv.INTER_AREA).astype(np.float32)
    tile_y, tile_x = np.indices((64, 64)) // 8
    kernel = np.where((tile_x + tile_y) % 2 == 0, 1.0, -1.0)
    # Normalising makes the acceptance threshold independent of board colour.
    return float(np.sum((small - small.mean()) * kernel) / (small.std() * 4096 + 1e-6))


def find_board(image):
    """Return ``(x, y, width, height)`` or ``None`` for a BGR screenshot."""
    if image is None or image.size == 0:
        return None
    gray = cv.cvtColor(image[..., :3], cv.COLOR_BGR2GRAY).astype(np.float32)
    grad_x = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3)
    grad_y = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=3)
    response_x = np.sum(np.maximum(grad_x, 0), axis=0) * np.sum(np.maximum(-grad_x, 0), axis=0)
    response_y = np.sum(np.maximum(grad_y, 0), axis=1) * np.sum(np.maximum(-grad_y, 0), axis=1)
    lines_x = _ranked_lines(response_x)
    lines_y = _ranked_lines(response_y)
    best = None
    best_score = -1e9

    # Pieces or surrounding UI can drown the grid on one axis. A board is
    # square, so reconstruct that axis from the clean seven-line sequence.
    if lines_x and not lines_y:
        for sequence in lines_x:
            for start in range(max(1, len(sequence) - 6)):
                sx = sequence[start:start + 7]
                if len(sx) < 7:
                    continue
                tile = int(round(np.median(np.diff(sx))))
                x0, x1 = sx[0] - tile, sx[6] + tile
                span = x1 - x0
                for y0 in range(0, max(1, gray.shape[0] - span + 1), max(2, tile // 8)):
                    box = (x0, y0, x1, y0 + span)
                    score = _checker_score(gray, box)
                    if score > best_score:
                        best_score, best = score, box
    elif lines_y and not lines_x:
        for sequence in lines_y:
            for start in range(max(1, len(sequence) - 6)):
                sy = sequence[start:start + 7]
                if len(sy) < 7:
                    continue
                tile = int(round(np.median(np.diff(sy))))
                y0, y1 = sy[0] - tile, sy[6] + tile
                span = y1 - y0
                for x0 in range(0, max(1, gray.shape[1] - span + 1), max(2, tile // 8)):
                    box = (x0, y0, x0 + span, y1)
                    score = _checker_score(gray, box)
                    if score > best_score:
                        best_score, best = score, box

    for sequence_x in lines_x:
        for sequence_y in lines_y:
            for start_x in range(max(1, len(sequence_x) - 6)):
                sx = sequence_x[start_x:start_x + 7]
                if len(sx) < 7:
                    continue
                dx = int(round(np.median(np.diff(sx))))
                for start_y in range(max(1, len(sequence_y) - 6)):
                    sy = sequence_y[start_y:start_y + 7]
                    if len(sy) < 7:
                        continue
                    dy = int(round(np.median(np.diff(sy))))
                    if min(dx, dy) < 12 or abs(dx - dy) > max(4, min(dx, dy) * 0.08):
                        continue
                    box = (sx[0] - dx, sy[0] - dy, sx[6] + dx, sy[6] + dy)
                    score = _checker_score(gray, box)
                    if score > best_score:
                        best_score, best = score, box
    if best is not None:
        # Coarse reconstruction above uses a stride; refine to exact pixels.
        coarse = best
        radius = 8
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                box = (coarse[0] + dx, coarse[1] + dy, coarse[2] + dx, coarse[3] + dy)
                score = _checker_score(gray, box)
                if score > best_score:
                    best_score, best = score, box
    if best is None or best_score < 0.35:
        return None
    x0, y0, x1, y1 = best
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)
