import numpy as np

def norm_by_closest(line, p, endpoint_tol=1e-8):
    """
    Compute the normal vector from cod to the closest point on a sampled polyline.
    - line: (N,2) array of sampled points along the distorted line (ordered).
    - cod: (2,) the query point.
    - endpoint_tol: tolerance for deciding if the computed closest point is an endpoint.

    Returns
    -------
    (norm_vec, closest_point) :
      norm_vec : ndarray (2,) normalized vector pointing from closest_point -> cod,
                 or None if undefined / endpoint case.
      closest_point : ndarray (2,) the interpolated closest point on the polyline,
                      or None if endpoint case.
    """

    # 1) find index of closest sampled point
    dists = np.linalg.norm(line - p, axis=1)
    idx = int(np.argmin(dists))

    # if the closest sampled point itself is a global endpoint -> return None
    if idx == 0 or idx == len(line) - 1:
        return None

    closest_point = line[idx]
    normal = p - closest_point
    # 3. normalize
    if np.linalg.norm(normal) > 0:
        normal = normal / np.linalg.norm(normal)

    return closest_point, normal
    
def best_line_fit(points):
    """
    Fit a line to a set of 2D points in normal form:
        x cosθ + y sinθ + c = 0
    
    Args:
        points (np.ndarray): shape (N, 2), list of (x, y) coordinates
    
    Returns:
        theta (float): angle of the unit normal vector (in radians)
        c (float): line offset in normal form
    """

    # Center the points (mean subtraction)
    mean = np.mean(points, axis=0)
    centered = points - mean

    # Perform SVD on centered coordinates
    u, s, vh = np.linalg.svd(centered, full_matrices=False)

    # Best-fit line direction (first principal component)
    direction = vh[0]

    # Normal vector is perpendicular to direction
    normal = np.array([-direction[1], direction[0]])
    # Normalize
    normal = normal / np.linalg.norm(normal)

    # Compute c from line equation: n·x + c = 0
    c = -np.dot(normal, mean)

    return normal, c

if __name__ == "__main__":
    # Example usage
    points = np.array([
        [0, 0],
        [0.0001, 1.1],
        [0.0002, 2],
        [0.0003, 2.9],
        [0.0004, 4.1]
    ])

    normal, direction = best_line_fit(points)
    print("Best-fit line direction:", direction)
    print("Normal vector:", normal)