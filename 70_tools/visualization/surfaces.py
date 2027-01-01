"""Render the optional S29-R O01 CAD display packs without re-simplification.

Both packs are external. Each block contains indexed triangles, CAD normals,
and an optional local origin in the owning link frame. Use only for display.
The bodies of parked fixtures are drawn as supplied, without contact inference.
"""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np

from .depth import axes, framing, samples


# A trusted manifest binds the owner, units, material, origin and block hashes.
# An SVC00 world-space export cannot be substituted for a link-local O01 pack.
PACKS = {
    "40eb27a9af6e9bb35ad2ec909adef0ea4ad55a6d29af868ec602c1e8b878f0b7": (9357, 44725808),
    "24c99a75a0926d8d0004f0db4bcd3aceb12a87f8112b533f79b0594b167b11ae": (65661, 107951932),
}


def manifest(folder):
    raw = (folder / "manifest.json").read_bytes()
    expected = PACKS.get(sha256(raw).hexdigest())
    if expected is None:
        raise ValueError("Unrecognized O01 CAD display pack")
    doc = json.loads(raw)
    if (doc["pose"] != "O01" or doc["static_only"] or doc["precision_flags"] or
            (doc["parts"], doc["triangles"]) != expected):
        raise ValueError("Wrong CAD pack frame or coverage")
    return doc


def block(folder, row, transform, positions_only):
    path = folder / row["file"]
    if path.parent != folder or path.is_symlink():
        raise ValueError("Expected a local mesh block")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed CAD block: {path.name}")
    with np.load(BytesIO(raw), allow_pickle=False) as local:
        vertices = local["v"]
        if vertices.shape != (row["vertices"], 3) or not np.isfinite(vertices).all():
            raise ValueError("Invalid CAD points")
        # Preserve the small features in a re-anchored mesh. Add the offset
        # before the link rotation and carry out both transforms in float64.
        rot = transform[:3, :3]
        points = vertices.astype(float) + row.get("origin", [0., 0., 0.])
        points = points @ rot.T + transform[:3, 3]
        if positions_only:
            return points, None, None
        normals = local["n"]
        faces = local["f"]
        if (normals.shape != vertices.shape or not np.isfinite(normals).all() or
                faces.shape != (row["triangles"], 3) or faces.dtype.kind != "u" or
                not faces.size or faces.max() >= len(points)):
            raise ValueError("Invalid CAD normals or triangles")
        return points, normals @ rot.T, faces


class View:
    """Two passes over vertices, one over triangles. Shared depth across blocks."""

    def __init__(self, azimuth, elevation, pixels):
        self.axes = axes(azimuth, elevation)
        self.pixels = pixels
        self.lo = np.full(2, np.inf)
        self.hi = -self.lo

    def include(self, vertices):
        xy = vertices @ self.axes[:2].T
        self.lo = np.minimum(self.lo, xy.min(0))
        self.hi = np.maximum(self.hi, xy.max(0))

    def allocate(self):
        self.w, self.h, self.scale, self.center = framing(self.lo, self.hi, self.pixels)
        n = self.w * self.h
        self.depth = np.full(n, -np.inf)
        self.owner = np.empty(n, dtype=np.int32)
        self.rgba = np.zeros((n, 4), dtype=np.uint8)

    def draw(self, vertices, normals, faces, rgb):
        xyz = vertices @ self.axes.T
        xyz[:, :2] -= self.center
        xyz[:, :2] *= self.scale
        xyz[:, :2] += [self.w / 2, self.h / 2]
        # Shade the supplied normals without merging coincident vertices
        # on opposite sides of a sharp rim. Palette albedos are linear.
        view = normals @ self.axes.T
        light = np.clip(.37 + .59 * np.maximum(view @ [.43, .58, .69], 0.)
                        + .21 * np.maximum(view @ [-.8, -.32, .50], 0.), 0., 1.14)
        for first in range(0, len(faces), 65536):
            face = faces[first:first + 65536]
            for pixel, k, z, s, t in samples(xyz[face], self.w, self.h):
                np.maximum.at(self.depth, pixel, z)
                front = np.flatnonzero(self.depth[pixel] == z)
                if not len(front):
                    continue
                # A pixel can occur repeatedly at an edge or tie. Only the
                # final nearest sample in this batch writes the color.
                dst = pixel[front]
                self.owner[dst] = -1
                np.maximum.at(self.owner, dst, front)
                take = front[self.owner[dst] == front]
                dst = pixel[take]
                a, b, c = light[face[k[take]]].T
                intensity = a + (b - a) * s[take] + (c - a) * t[take]
                linear = np.clip(intensity[:, None] * rgb, 0., 1.)
                self.rgba[dst, :3] = np.rint(255 * linear ** (1 / 2.2)).astype(np.uint8)
                self.rgba[dst, 3] = 255

    def image(self):
        span = np.array([self.w, self.h]) / self.scale
        return self.rgba.reshape(self.h, self.w, 4), self.center, span


def render(folder, poses, pixels=((3080, 940), (1620, 1020))):
    """Project a verified pack at body-frame poses from the S29-R URDF."""
    doc = manifest(folder)
    views = {"all": View(-19, 26, pixels[0]), "arm_A": View(-27, 32, pixels[1]),
             "arm_B": View(-27, 32, pixels[1])}
    for first_pass in (True, False):
        if not first_pass:
            for view in views.values():
                view.allocate()
        count = 0
        for row in doc["meshes"]:
            name = row["body"]
            link = "CUBE_R2" if name == "CUBE_WORLD" else name
            transform = np.asarray(poses[link], dtype=float)
            v, n, f = block(folder, row, transform, first_pass)
            color = doc["palette"][row["material"]][0]
            for view in (views["all"], views.get(link[:5])):
                if view is not None:
                    if first_pass:
                        view.include(v)
                    else:
                        view.draw(v, n, f, color)
            count += row["triangles"]
        if count != doc["triangles"]:
            raise ValueError("Incomplete display pack")
    return {key: view.image() for key, view in views.items()}
