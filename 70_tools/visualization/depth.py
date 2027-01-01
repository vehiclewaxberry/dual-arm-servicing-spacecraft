"""Opaque orthographic display of the supplied triangles, in either winding.

No remeshing, welding, hole filling or collision calculations. Depth increases
toward the camera. Ties use the last face in input order, even across batches.
"""
import math

import numpy as np


def _spans(points, width, height):
    """Pixel centres are (i + 0.5, j + 0.5). A clipped box can be empty."""
    lo = np.maximum(np.ceil(points[:, :, :2].min(1) - .5), 0)
    hi = np.minimum(np.floor(points[:, :, :2].max(1) - .5), [width - 1, height - 1])
    size = np.maximum(hi - lo + 1, 0).astype(np.int64)
    return lo.astype(np.int64), size[:, 0], size.prod(axis=1)


def raster(points, colors, width, height, *, batch=160_000):
    """Nearest opaque face at each sample in pixel coordinates. Row 0 is bottom."""
    points = np.asarray(points, dtype=float)
    colors = np.asarray(colors, dtype=float)
    if (width < 1 or height < 1 or batch < 1 or points.ndim != 3 or
            points.shape[1:] != (3, 3) or colors.shape != (len(points), 4) or
            not np.isfinite(points).all() or not np.isfinite(colors).all() or
            np.any(colors[:, 3] != 1)):
        raise ValueError("Expected finite triangles and one opaque RGBA per face")
    depth = np.full(width * height, -np.inf)
    owner = np.full(width * height, -1, dtype=np.int64)
    for pixel, k, z, _, _ in samples(points, width, height, batch):
        np.maximum.at(depth, pixel, z)
        front = depth[pixel] == z
        np.maximum.at(owner, pixel[front], k[front])
    palette = np.vstack([colors, [0., 0., 0., 0.]])
    return np.rint(255 * np.clip(palette, 0, 1)).astype(np.uint8)[owner.reshape(height, width)]


def samples(points, width, height, batch=160_000):
    """Yield covered pixels, face indices, depths and two barycentric weights."""
    # Bound both the triangle metadata and the sample buffer. Even one large
    # projected panel can cover several batches.
    for first in range(0, len(points), 65_536):
        tri = points[first:first + 65_536]
        a = tri[:, 0]
        u = tri[:, 1] - a
        v = tri[:, 2] - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        lo, nx, counts = _spans(tri, width, height)
        counts[det == 0] = 0
        ends = counts.cumsum()
        for begin in range(0, int(ends[-1]), batch):
            offset = np.arange(begin, min(begin + batch, ends[-1]))
            k = np.searchsorted(ends, offset, side="right")
            yy, xx = np.divmod(offset + counts[k] - ends[k], nx[k])
            x, y = xx + lo[k, 0], yy + lo[k, 1]
            dx, dy = x + .5 - a[k, 0], y + .5 - a[k, 1]
            s = (dx * v[k, 1] - dy * v[k, 0]) / det[k]
            t = (dy * u[k, 0] - dx * u[k, 1]) / det[k]
            # Include the common edge on both faces to prevent cracks from
            # roundoff. Shared samples are resolved by depth, without culling.
            inside = (s >= -1e-10) & (t >= -1e-10) & (s + t <= 1 + 1e-10)
            pixel = (x + width * y)[inside]
            k = k[inside]
            z = a[k, 2] + s[inside] * u[k, 2] + t[inside] * v[k, 2]
            yield pixel, k + first, z, s[inside], t[inside]


def axes(azimuth, elevation):
    a, e = map(math.radians, (azimuth, elevation))
    ca, sa, ce, se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)
    return np.array([[-sa, ca, 0], [-ca * se, -sa * se, ce], [ca * ce, sa * ce, se]])


def framing(lo, hi, max_pixels):
    span = hi - lo
    if min(max_pixels) < 1 or not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError("Degenerate view")
    scale = min(np.asarray(max_pixels) / span)
    w, h = np.maximum(np.ceil(span * scale).astype(int), 1)
    return w, h, scale, (hi + lo) / 2


def orthographic(triangles, colors, azimuth, elevation, max_pixels):
    """Return an equal-scale RGBA image, centre, and physical XY span."""
    if not len(triangles):
        raise ValueError("Empty view")
    xyz = np.asarray(triangles) @ axes(azimuth, elevation).T
    xy = xyz[:, :, :2]
    w, h, scale, center = framing(xy.min((0, 1)), xy.max((0, 1)), max_pixels)
    xy -= center
    xy *= scale
    xy += [w / 2, h / 2]
    return raster(xyz, colors, w, h), center, np.array([w, h]) / scale
