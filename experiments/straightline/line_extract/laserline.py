import cv2
import numpy as np

from pathlib import Path

import cv2
import numpy as np


def extract_laser_line(image_path, bin_size=1.0, min_points_per_bin=3):
    """
    Extract a single laser line from an image in an orientation-independent way.

    Args:
        image_path (str): Path to the captured image.
        bin_size (float): Sampling step along the dominant line direction.
        min_points_per_bin (int): Minimum number of pixels required in one bin.

    Returns:
        line_points (ndarray): Nx2 array of (x, y) points along the extracted line.
        line_mask (ndarray): Binary mask of the extracted connected component.
    """
    # --- Step 1: Load and preprocess ---
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Step 2: Enhance bright thin structures ---
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    enhanced = cv2.normalize(gray_blur.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)

    # --- Step 3: Adaptive threshold ---
    thresh = cv2.adaptiveThreshold(
        (enhanced * 255).astype(np.uint8),
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=-10,
    )

    # --- Step 4: Morphological cleaning ---
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # --- Step 5: Largest connected component ---
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        raise RuntimeError("No line detected.")

    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    line_mask = (labels == largest_label).astype(np.uint8)

    ys, xs = np.where(line_mask > 0)
    if len(xs) < 2:
        raise RuntimeError("Too few pixels in detected line.")

    pts = np.column_stack([xs, ys]).astype(np.float32)  # shape (N, 2)

    # --- Step 6: PCA to find dominant direction ---
    center = pts.mean(axis=0, keepdims=True)
    pts_centered = pts - center

    cov = np.cov(pts_centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]

    # principal axis and normal axis
    v1 = eigvecs[:, 0]  # dominant direction
    v2 = eigvecs[:, 1]  # perpendicular direction

    # Project to local coordinates
    s = pts_centered @ v1   # coordinate along line
    t = pts_centered @ v2   # coordinate across line

    # --- Step 7: Sample centerline along dominant axis ---
    s_min, s_max = s.min(), s.max()
    bin_edges = np.arange(s_min, s_max + bin_size, bin_size)

    line_points = []
    for i in range(len(bin_edges) - 1):
        left = bin_edges[i]
        right = bin_edges[i + 1]
        idx = (s >= left) & (s < right)
        if np.count_nonzero(idx) < min_points_per_bin:
            continue

        s_mean = np.mean(s[idx])
        t_mean = np.mean(t[idx])

        # Map back to image coordinates
        pt = center[0] + s_mean * v1 + t_mean * v2
        line_points.append(pt)

    if len(line_points) == 0:
        raise RuntimeError("Failed to extract centerline points.")

    line_points = np.asarray(line_points, dtype=np.float32)

    # Sort from one end to the other
    rel = line_points - center
    s_line = rel @ v1
    order = np.argsort(s_line)
    line_points = line_points[order]

    # plt.imshow(img)
    # plt.scatter(line_points[:, 0], line_points[:, 1], c='r', s=1)
    # plt.axis('off')
    # plt.show()


    return line_points


    # --- Step 7: Optional refinement (fit a polyline or line model) ---
    # You can later fit np.polyfit(x, y, deg=1) or higher if you need a smooth model.


    return line_points
# import matplotlib.pyplot as plt
def crop_line_to_roi(line_points, H, W, roi=1.0):
    """
    Keep only points inside the central rectangular ROI.

    Args:
        line_points (ndarray): (N, 2)
        H, W (int): image height and width
        roi (float): ratio in (0, 1], e.g. 0.8 keeps central 80%

    Returns:
        ndarray: cropped line points
    """
    if roi >= 1.0:
        return line_points

    margin_x = (1.0 - roi) * W / 2.0
    margin_y = (1.0 - roi) * H / 2.0

    x_min, x_max = margin_x, W - margin_x
    y_min, y_max = margin_y, H - margin_y

    mask = (
        (line_points[:, 0] >= x_min) &
        (line_points[:, 0] <= x_max) &
        (line_points[:, 1] >= y_min) &
        (line_points[:, 1] <= y_max)
    )

    return line_points[mask]


def extract_from_images(image_folder, roi=1.0, min_points=5):
    """
    Extract laser lines from all JPG images in a folder.
    Points outside the ROI are removed. If no sufficient points remain,
    the whole line is ignored.

    Args:
        image_folder (str or Path): folder containing images
        roi (float): central ROI ratio in (0, 1]
        min_points (int): minimum remaining points to keep a line

    Returns:
        list[np.ndarray]: list of cropped line point arrays
    """
    image_folder = Path(image_folder)
    line_points_list = []

    for image_path in sorted(image_folder.glob("*.jpg")):
        img = cv2.imread(str(image_path))
        if img is None:
            continue

        H, W = img.shape[:2]

        try:
            line_points = extract_laser_line(str(image_path))
        except Exception as e:
            print(f"Skipping {image_path.name}: {e}")
            continue

        # remove points outside ROI
        line_points = crop_line_to_roi(line_points, H, W, roi=roi)

        # if line is entirely outside ROI, or too few points remain, ignore it
        if len(line_points) < min_points:
            print(f"Skipping {image_path.name}: no valid points inside ROI")
            continue

        line_points_list.append(line_points)

    return line_points_list



if __name__ == "__main__":
    import matplotlib.pyplot as plt
    

    
    image_folder = "data/straightline/laser1"  # Replace with your image path
    image_folder = 'doc/journal/straightline/figures/laser_samples'
    lines_pts_list = extract_from_images(image_folder)
    plt.figure()
    plt.gca().invert_yaxis()
    plt.axis('off')
    for line in lines_pts_list:
        # plt.imshow(cv2.cvtColor(cv2.imread(str(image_folder / "image.jpg")), cv2.COLOR_BGR2RGB))
        plt.scatter(line[:, 0], line[:, 1], s=1)
    # plt.title("Extracted Laser Line Points")
    plt.show()

    # line_pts = extract_laser_line(image_path, show_debug=True)

    # # Plot extracted line points
    # plt.figure()
    # plt.imshow(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB))
    # plt.scatter(line_pts[:, 0], line_pts[:, 1], c='r', s=1)
    # plt.title("Extracted Laser Line Points")
    # plt.show()