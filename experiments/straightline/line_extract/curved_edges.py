"""Extract ordered subpixel Canny chains with orientation-guided linking."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def split_corners(trace, angle=40, window=10):
    """Split at sharp changes between directions measured over several edgels."""
    if len(trace) <= 2 * window:
        return [trace]
    incoming = trace[window:-window] - trace[:-2 * window]
    outgoing = trace[2 * window:] - trace[window:-window]
    lengths = np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
    cosine = np.divide(np.sum(incoming * outgoing, axis=1), lengths,
                       out=np.ones_like(lengths), where=lengths > 0)
    hits = np.flatnonzero(cosine < np.cos(np.deg2rad(angle)))
    if not len(hits):
        return [trace]
    groups = np.split(hits, np.flatnonzero(np.diff(hits) > window) + 1)
    cuts = [window + group[np.argmin(cosine[group])] for group in groups]
    return [trace[a:b+1] for a, b in zip([0, *cuts], [*cuts, len(trace)-1])]


def extract(gray, min_length=250, low=50, high=150, max_turn=35, corner_angle=30):
    smooth = cv2.GaussianBlur(gray, (0, 0), 1)
    y, x = np.nonzero(cv2.Canny(smooth, low, high, L2gradient=True))
    if not len(x):
        return []
    points = np.column_stack((x, y)).astype(np.float32)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    normals = np.column_stack((gx[y, x], gy[y, x]))
    normals /= np.maximum(mag[y, x, None], 1e-6)

    def sample(q):
        # Remap in rows shorter than OpenCV's image dimension limit.
        return np.concatenate([
            cv2.remap(mag, chunk[:, :1], chunk[:, 1:], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).ravel()
            for chunk in np.array_split(q, (len(q) + 15999) // 16000)
        ])

    left, right = sample(points - normals), sample(points + normals)
    curvature = left - 2 * mag[y, x] + right
    shift = np.divide(0.5 * (left - right), curvature, out=np.zeros_like(left),
                      where=curvature < -1e-6)
    points += np.clip(shift, -0.5, 0.5)[:, None] * normals

    lookup = np.full(gray.shape, -1, dtype=np.int32)
    lookup[y, x] = np.arange(len(x))
    links = []
    min_agreement = np.cos(np.deg2rad(max_turn))
    for dx, dy in ((1, 0), (-1, 1), (0, 1), (1, 1)):
        nx, ny = x + dx, y + dy
        inside = (nx >= 0) & (nx < gray.shape[1]) & (ny < gray.shape[0])
        i = np.flatnonzero(inside)
        j = lookup[ny[i], nx[i]]
        i, j = i[j >= 0], j[j >= 0]
        agreement = np.sum(normals[i] * normals[j], axis=1)
        step = points[j] - points[i]
        distance = np.linalg.norm(step, axis=1)
        direction = step / np.maximum(distance[:, None], 1e-6)
        across = np.maximum(np.abs(np.sum(normals[i] * direction, axis=1)),
                            np.abs(np.sum(normals[j] * direction, axis=1)))
        keep = (agreement >= min_agreement) & (across <= 0.8) & (distance > 0)
        score = across + 1 - agreement + 0.05 * distance
        links.extend(zip(score[keep].tolist(), i[keep].tolist(), j[keep].tolist()))

    neighbours = [[] for _ in points]
    for _, i, j in sorted(links):
        if len(neighbours[i]) == 2 or len(neighbours[j]) == 2:
            continue
        # An interior point needs one neighbour on each side of its tangent.
        if any(adj and np.dot(points[adj[0]] - points[a], points[b] - points[a]) >= 0
               for a, b, adj in ((i, j, neighbours[i]), (j, i, neighbours[j]))):
            continue
        neighbours[i].append(j)
        neighbours[j].append(i)

    seen = np.zeros(len(points), dtype=bool)
    chains = []
    for start, adj in enumerate(neighbours):
        if len(adj) != 1 or seen[start]:
            continue
        chain = []
        i = start
        while not seen[i]:
            chain.append(i)
            seen[i] = True
            i = next((j for j in neighbours[i] if not seen[j]), i)
        # A rounded join can evade a short-window test but still turn sharply
        # across a wider window.
        for piece in split_corners(points[chain], angle=corner_angle, window=24):
            for trace in split_corners(piece, angle=corner_angle, window=10):
                length = np.linalg.norm(np.diff(trace, axis=0), axis=1).sum()
                if length >= min_length:
                    chains.append((length, trace))
    return [trace for _, trace in sorted(chains, key=lambda item: -item[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--min-length", type=float, default=250)
    parser.add_argument("--low", type=float, default=50)
    parser.add_argument("--high", type=float, default=150)
    parser.add_argument("--max-turn", type=float, default=35)
    parser.add_argument("--corner-angle", type=float, default=30,
                        help="split abrupt turns exceeding this many degrees")
    args = parser.parse_args()
    if not (0 <= args.low < args.high and 0 < args.max_turn < 90 and args.min_length > 0):
        parser.error("require 0 <= low < high, 0 < max-turn < 90, and positive min-length")
    if not 0 < args.corner_angle < 180:
        parser.error("--corner-angle must be between 0 and 180 degrees")
    paths = sorted(p for p in args.folder.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    if not paths:
        parser.error("no images found")
    overlays = args.out_dir / "overlays"
    overlays.mkdir(parents=True, exist_ok=True)
    data = {}
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OSError(f"Cannot read {path}")
        lines = extract(gray, args.min_length, args.low, args.high, args.max_turn,
                        args.corner_angle)
        data[str(path)] = [line.tolist() for line in lines]
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for i, line in enumerate(lines):
            hsv = np.uint8([[[(67 * i) % 180, 220, 255]]])
            color = tuple(map(int, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]))
            cv2.polylines(canvas, [np.rint(line * 16).astype(np.int32)], False,
                          color, 2, cv2.LINE_AA, shift=4)
        if not cv2.imwrite(str(overlays / f"{path.name}.png"), canvas):
            raise OSError(f"Cannot save overlay for {path}")
        print(f"{path.name}: {len(lines)} chains", flush=True)
    (args.out_dir / "chains.json").write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    main()
