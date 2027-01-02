"""Render one recorded event using S29-R display meshes. Optional NumPy and Matplotlib."""
import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from matplotlib import pyplot as plt

import replay
from kinematics.arm_chain import compose, origin, read_chains, vector
from visualization.depth import orthographic
from visualization.mesh import face_colors, load_mesh, transform_vf
from visualization.video import check_nonblank


def link_poses(source, frame):
    poses = {}
    for k, chain in enumerate(read_chains(source)):
        angles = [math.radians(x) for x in frame["angles"][k*6:k*6+6]]
        fingers = [x / 1000 for x in frame["fingers"][k*2:k*2+2]]
        poses.update(chain.link_poses(angles, fingers))
    return poses


def scene(root, frame):
    """Yield transformed display meshes. Read only the 20 inventoried mesh files."""
    source = root / replay.MODEL
    poses = link_poses(source, frame)
    ref = replay.reference()
    allowed = {entry["path"]: entry["sha256"]
               for entry in json.loads(ref.MANIFEST.read_bytes())["files"]
               if entry["path"].endswith(".stl")}
    for link in ElementTree.parse(source).getroot().findall("link"):
        name = link.attrib["name"]
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            path = (source.parent / mesh.attrib["filename"]).resolve()
            digest = allowed.pop(path.relative_to(root).as_posix())
            geometry = load_mesh(path)
            if ref.sha256(path) != digest:
                raise ValueError(f"Mesh changed during read: {path.name}")
            # These are already simplified display assets. A second spatial
            # clustering pass can merge unrelated thin sheets or remove trim.
            vertices, faces = geometry
            scale = vector(mesh.get("scale", "1 1 1").split())
            vertices, faces = transform_vf(vertices * scale, faces, compose(poses[name], origin(visual)))
            color = "#b2c4d3" if name == "CUBE_R2" else (
                "#357fcd" if name.startswith("arm_A__") else "#e78736")
            yield name, vertices, faces, color
    if allowed:
        raise ValueError("Incomplete visual set")


def project(ax, triangles, colors, azimuth, elevation, pixels=(3080, 940)):
    """Parallel projection in metres with per-sample occlusion."""
    return display(ax, orthographic(triangles, colors, azimuth, elevation, pixels))


def display(ax, projection):
    rgba, center, span = projection
    lo, hi = center - span / 2, center + span / 2
    ax.imshow(rgba, extent=(lo[0], hi[0], lo[1], hi[1]), origin="lower",
              interpolation="hanning")
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    return center, span * 1.06


def fit(ax, center, span):
    for c, w, limit in zip(center, span, (ax.set_xlim, ax.set_ylim)):
        limit(c - w/2, c + w/2)


def plot(root, cycle, stage, metric, surface_pack=None):
    run = replay.inspect(root)["cycles"][cycle - 1]
    event = run["stages"][stage]
    line = event["row"][metric + "_csv_line"]
    frame = event["frames"][line]
    if surface_pack is not None:
        from visualization.surfaces import render
        projections = render(surface_pack, link_poses(root / replay.MODEL, frame))
    else:
        triangles, colors, groups = [], [], []
        for name, v, f, color in scene(root, frame):
            triangles.append(v[f])
            colors.append(face_colors(v, f, color, light=(.75, -.35, .85), shade=(.42, 1.0)))
            groups.append(np.full(len(f), name[:5]))
        triangles, colors, groups = map(np.concatenate, (triangles, colors, groups))
    fig = plt.figure(figsize=(9, 7.4), dpi=120, facecolor="white")
    overview = fig.add_axes([.05, .525, .90, .335])
    whole = (display(overview, projections["all"]) if surface_pack is not None
             else project(overview, triangles, colors, -19, 26))
    fit(overview, *whole)
    views = []
    for i, side in enumerate("AB"):
        x = .05 + .46*i
        ax = fig.add_axes([x, .135, .44, .31])
        if surface_pack is not None:
            center, width = display(ax, projections["arm_" + side])
        else:
            selected = groups == "arm_" + side
            center, width = project(ax, triangles[selected], colors[selected], -27, 32, (1620, 1020))
        views.append((ax, center, width))
        fig.text(x+.22, .464, f"Arm {side}", color=("#285ea8", "#a44b08")[i],
                 ha="center", weight="bold", fontsize=12)
    common_span = np.maximum(views[0][2], views[1][2])
    for ax, center, _ in views:
        fit(ax, center, common_span)
    for y in (.51, .111):
        fig.add_artist(plt.Line2D((.055,.945), (y,y), color="#d7e0e6", lw=.8))
    fig.add_artist(plt.Line2D((.50,.50), (.135,.485), color="#d7e0e6", lw=.8))
    labels = {"identity": "Peak rotation from identity", "cycle_start": "Peak rotation from cycle start",
              "speed": "Peak joint speed magnitude", "margin": "Minimum joint angle margin"}
    fig.text(.055, .942, f"S29-R   /   Cycle {cycle}   /   Stage {stage}", weight="bold",
             fontsize=16, color="#152d42")
    fig.text(.055, .895, labels[metric], color="#43596b")
    fig.text(.945, .898, f"t = {frame['t']:.6f} s", ha="right", color="#43596b")
    fig.text(.055, .067, f"{run['source']}   /   line {line}   /   body frame   /   arm views at equal scale",
             color="#43596b", fontsize=9)
    caption = ("CAD surfaces, O01 fixed items and engineering colors. No collision evaluation."
               if surface_pack is not None else "Simplified visual meshes only. No workpieces or collision evaluation.")
    fig.text(.055, .027, caption,
             color="#536879", fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cycle", type=int, choices=(1, 2), required=True)
    parser.add_argument("--stage", type=int, choices=range(17), required=True)
    parser.add_argument("--metric", choices=("identity", "cycle_start", "speed", "margin"),
                        default="identity")
    parser.add_argument("--png", type=Path, required=True, help="New PNG path outside input tree")
    parser.add_argument("--surface-pack", type=Path, help="External S29-R O01 exterior-verified or exterior-full directory")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    pack = args.surface_pack.resolve(strict=True) if args.surface_pack else None
    target = args.png.resolve()
    if (target.is_relative_to(root) or (pack and target.is_relative_to(pack)) or
            target.suffix.lower() != ".png" or args.png.is_symlink()):
        parser.error("Choose a new PNG outside the input tree")
    if target.exists():
        raise FileExistsError(target)
    fig = plot(root, args.cycle, args.stage, args.metric, pack)
    try:
        if not check_nonblank(fig)[0]:
            raise ValueError("The output figure has too little contrast")
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("xb") as output:
            fig.savefig(output, format="png", dpi=180)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
