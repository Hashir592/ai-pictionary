"""Turn a drawing into the numbers the models read.

A drawing is a list of strokes. One stroke is [[x1, x2, ...], [y1, y2, ...]].
The Quick, Draw! files are already "simplified"; drawings from our demo are raw
mouse points, so we simplify them the same way Google did:
  1. move the drawing to the top-left corner
  2. scale it so the largest side is 255
  3. add one point every 1 unit along each line (resampling)
  4. remove points that add no shape (Ramer-Douglas-Peucker, epsilon = 2)

Training and the demo both use this file, so they always match.
"""

import numpy as np

MAX_POINTS = 128     # longer drawings are cut, shorter ones are padded with zeros
NUM_FEATURES = 5     # x, y, dx, dy, pen_up


def resample(points, spacing=1.0):
    """Place points every `spacing` units along a polyline."""
    if len(points) < 2:
        return points
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(steps)])
    total = distance[-1]
    if total == 0:
        return points[:1]
    targets = np.append(np.arange(0.0, total, spacing), total)
    x = np.interp(targets, distance, points[:, 0])
    y = np.interp(targets, distance, points[:, 1])
    return np.stack([x, y], axis=1)


def rdp(points, epsilon=2.0):
    """Ramer-Douglas-Peucker: keep only the points that matter for the shape."""
    if len(points) < 3:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    todo = [(0, len(points) - 1)]
    while todo:
        first, last = todo.pop()
        if last - first < 2:
            continue
        start, end = points[first], points[last]
        middle = points[first + 1:last] - start
        line = end - start
        length = np.hypot(*line)
        if length == 0:
            dist = np.hypot(middle[:, 0], middle[:, 1])
        else:
            dist = np.abs(line[0] * middle[:, 1] - line[1] * middle[:, 0]) / length
        far = int(np.argmax(dist))
        if dist[far] > epsilon:
            split = first + 1 + far
            keep[split] = True
            todo.append((first, split))
            todo.append((split, last))
    return points[keep]


def simplify_drawing(strokes):
    """KEY POINT (preprocessing): raw mouse strokes -> the same format as the Quick, Draw! simplified files."""
    strokes = [np.array(s[:2], dtype=np.float64).T for s in strokes if len(s[0]) > 0]
    if not strokes:
        return []
    everything = np.concatenate(strokes)
    low = everything.min(axis=0)
    size = (everything.max(axis=0) - low).max()
    scale = 255.0 / size if size > 0 else 1.0

    result = []
    for points in strokes:
        points = rdp(resample((points - low) * scale), epsilon=2.0)
        points = np.rint(points).astype(int)
        result.append([points[:, 0].tolist(), points[:, 1].tolist()])
    return result


def to_points(strokes):
    """Simplified strokes -> array (number_of_points, 3): x, y (0-255), pen_up."""
    rows = []
    for xs, ys in (s[:2] for s in strokes):
        for i, (x, y) in enumerate(zip(xs, ys)):
            rows.append((x, y, 1 if i == len(xs) - 1 else 0))
    return np.array(rows[:MAX_POINTS], dtype=np.uint8).reshape(-1, 3)


def pack(strokes):
    """KEY POINT (padding): fixed-size array (MAX_POINTS, 3) plus the number of real points."""
    points = to_points(strokes)
    packed = np.zeros((MAX_POINTS, 3), dtype=np.uint8)
    packed[:len(points)] = points
    return packed, len(points)
