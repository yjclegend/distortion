import cv2
import numpy as np
from calibration.dc.straightline.line_dc_base import LineDC


def correct_image_full_fov_no_interp(img: np.ndarray, dc_line: LineDC):
    """
    Forward-correct an image onto a larger canvas so all original pixels remain visible.
    No interpolation is used.

    Assumes:
        dc_line.undistort(points) maps distorted pixel coordinates
        -> corrected pixel coordinates.

    Returns:
        out_img: corrected image on expanded canvas
        offset: (offset_x, offset_y)
    """
    h, w = img.shape[:2]
    is_color = (img.ndim == 3)

    # Original distorted pixel grid
    xx, yy = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32)
    )
    pts_d = np.stack([xx.ravel(), yy.ravel()], axis=1)  # (N, 2)

    # Forward map: distorted -> corrected
    pts_u = dc_line.undistort(pts_d).astype(np.float32)

    # Bounding box in corrected coordinates
    min_xy = np.floor(pts_u.min(axis=0)).astype(np.int32)
    max_xy = np.ceil(pts_u.max(axis=0)).astype(np.int32)

    min_x, min_y = min_xy
    max_x, max_y = max_xy

    new_w = int(max_x - min_x + 1)
    new_h = int(max_y - min_y + 1)

    offset_x = -min_x
    offset_y = -min_y

    # Shift corrected coords into output canvas and round to nearest pixel
    xu = np.round(pts_u[:, 0] + offset_x).astype(np.int32)
    yu = np.round(pts_u[:, 1] + offset_y).astype(np.int32)

    valid = (xu >= 0) & (xu < new_w) & (yu >= 0) & (yu < new_h)
    xu = xu[valid]
    yu = yu[valid]

    # Source pixels
    if is_color:
        src_vals = img.reshape(-1, img.shape[2])[valid]
        out_img = np.zeros((new_h, new_w, img.shape[2]), dtype=img.dtype)
    else:
        src_vals = img.reshape(-1)[valid]
        out_img = np.zeros((new_h, new_w), dtype=img.dtype)

    # Optional occupancy/count map if you want to inspect collisions
    count = np.zeros((new_h, new_w), dtype=np.uint16)

    # Forward splat without interpolation
    out_img[yu, xu] = src_vals
    count[yu, xu] += 1

    return out_img, (int(offset_x), int(offset_y)), count


if __name__ == "__main__":
    dc_line: LineDC = LineDC.load_model("line_dc_rfm_laser")
    name = "20241104-120645-936"
    name = '20241104-123115-011'
    name = '20241104-123401-542'

    img = cv2.imread(f"data/decoupled/laptop/outdoor/{name}.jpg", cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError("Cannot read input.jpg")

    corrected, offset, count = correct_image_full_fov_no_interp(img, dc_line)
    corrected = cv2.resize(corrected, img.shape[1::-1], dst=corrected, interpolation=cv2.INTER_NEAREST)

    cv2.imwrite(f"corrected_{name}.png", corrected)
    print("Saved corrected_no_interp.png")
    print("Offset:", offset)
    print("Output shape:", corrected.shape)

# if __name__ == "__main__":
#     dc_line: LineDC = LineDC.load_model("line_dc_rfm_laser")

#     img = cv2.imread("data/decoupled/laptop/outdoor/20241104-120645-936.jpg")
#     if img is None:
#         raise FileNotFoundError("Cannot read input.jpg")

#     corrected = correct_image(img, dc_line)

#     cv2.imwrite("corrected.jpg", corrected)