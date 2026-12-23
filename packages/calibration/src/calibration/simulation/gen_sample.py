import math
import numpy as np

def gen_grid(r, num=100, extend=None):
    if extend is not None:
        r *= extend
    xs_i = np.linspace(-r/2, r/2, num)
    x, y = np.meshgrid(xs_i, xs_i)
    image_i = np.column_stack([x.flatten(), y.flatten(), np.ones_like(x.flatten())])
    return image_i

def gen_rect(r, num=100):
    rs = np.linspace(-r/2, r/2, num)
    x = np.concatenate((rs, rs, np.zeros_like(rs) - r/2, np.zeros_like(rs) + r/2)) 
    y = np.concatenate((np.zeros_like(rs) + r/2, np.zeros_like(rs) - r/2, rs, rs))
    points = np.column_stack((x, y, np.ones_like(x)))
    return points

def gen_ring(r, num = 100):
    rad = np.linspace(0, np.pi, num)
    xs = r*np.cos(rad)
    ys = r*np.sin(rad)
    x = np.concatenate((xs, xs))
    y = np.concatenate((ys, -ys))
    points = np.column_stack((x, y, np.ones_like(x)))
    return points

def gen_norm_line(norm_rad, c, r, num=1000):
    """
    Generate `num` points along the segment of the line
        x cos(theta) + y sin(theta) + c = 0
    that lies inside the square [-r/2, r/2] x [-r/2, r/2].

    Args:
        theta : float
            Angle of the line's normal vector (radians).
        c : float
            Offset parameter in line equation.
        r : float
            Side length of the square.
        num : int
            Number of points to sample along the line segment.

    Returns:
        points : (num, 2) array of sampled points inside the square.
                 If no intersection exists, returns empty array.
    """
    nx, ny = np.cos(norm_rad), np.sin(norm_rad)   # normal

    half = r / 2.0
    x_min, x_max = -half, half
    y_min, y_max = -half, half

    pts = []

    # Intersection with vertical edges (x = const)
    for x in [x_min, x_max]:
        if abs(ny) > 1e-12:
            y = (-c - nx * x) / ny
            if y_min - 1e-12 <= y <= y_max + 1e-12:
                pts.append([x, y])

    # Intersection with horizontal edges (y = const)
    for y in [y_min, y_max]:
        if abs(nx) > 1e-12:
            x = (-c - ny * y) / nx
            if x_min - 1e-12 <= x <= x_max + 1e-12:
                pts.append([x, y])

    # Remove duplicates, keep unique intersection points
    if len(pts) < 2:
        return np.empty((0, 2))
    pts = np.unique(np.round(pts, 12), axis=0)

    if len(pts) < 2:
        return np.empty((0, 2))

    p1, p2 = pts[:2]

    # sample num points between p1 and p2
    t_vals = np.linspace(0, 1, num)
    seg_points = (1 - t_vals)[:, None] * p1 + t_vals[:, None] * p2
    return seg_points


if __name__ == "__main__":
    image = gen_ring(r=10, num=10)
    image = gen_norm_line(45/180*math.pi, r=10, c=0, num=1000)
    import matplotlib.pyplot as plt
    plt.scatter(image[:, 0], image[:, 1])
    plt.show()