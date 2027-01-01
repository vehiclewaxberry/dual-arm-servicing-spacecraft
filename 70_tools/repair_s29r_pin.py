"""Create a separate S29-R PY3A pin and, optionally, a repaired assembly copy.

Inputs are the named O01/SVC00 OCCT BinTools solids or the isolated original
pin. These external CAD files are distinct from the 20 visual STL assets.
Tested with cadquery-ocp-novtk 8.0.1.2.0, NumPy and SciPy. Lengths are in mm.

    python 70_tools/repair_s29r_pin.py --source O01.bin --out new-directory

No file in the delivery is rewritten. No mass property is propagated to a
dynamics model. The reference assembly and its inventory stay authoritative.
"""
import argparse
import hashlib
import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import make_interp_spline

from OCP.BinTools import BinTools
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeSolid
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepTools import BRepTools_ReShape
from OCP.ElSLib import ElSLib
from OCP.Geom import Geom_CylindricalSurface
from OCP.Geom2d import Geom2d_BSplineCurve, Geom2d_Line
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.ShapeFix import ShapeFix_ShapeTolerance
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import (TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_SOLID,
                        TopAbs_VERTEX)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape, TopoDS_Shell, TopoDS_Wire
from OCP.collections import Array1_double, Array1_gp_Pnt2d, Array1_int
from OCP.gp import gp_Dir2d, gp_Pnt2d

SOURCES = {
    "d2b3434836c3372adf63d97cc8835782e3b4662c9e24099d95d8e0674cf8e612": "O01",
    "11b27687d73f11d1c1a295ee1de81ea06541ec8fb599c36b6b11de593869fa23": "SVC00",
    "979002c4b360ae17e7705dc7685237290ad8301b5e79445c02cba0df349641be": "PIN",
}
PIN = "PY3A_P828_04_pin"
PIN_INDEX = 58261  # Zero-based, valid only for the two pinned assemblies above.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def children(shape, kind):
    explorer = TopExp_Explorer(shape, kind)
    cast = {TopAbs_EDGE: TopoDS.Edge, TopAbs_VERTEX: TopoDS.Vertex,
            TopAbs_FACE: TopoDS.Face, TopAbs_SOLID: TopoDS.Solid}[kind]
    while explorer.More():
        yield cast(explorer.Current())
        explorer.Next()


def read(source):
    shape = TopoDS_Shape()
    BinTools.Read_s(shape, source)
    require(not shape.IsNull(), "Null BinTools shape")
    return shape


def serialized(shape):
    stream = io.BytesIO()
    BinTools.Write_s(shape, stream)
    stream.seek(0)
    return stream


def array(cls, values):
    result = cls(1, len(values))
    for i, item in enumerate(values, 1):
        result.SetValue(i, item)
    return result


def project_trims(builder, face):
    """Interpolate the existing 3D trim on the torus, keeping its UV branch."""
    surface = BRepAdaptor_Surface(face)
    torus = surface.Torus()
    for edge in children(face, TopAbs_EDGE):
        curve = BRepAdaptor_Curve(edge)
        old = BRep_Tool.CurveOnSurface_s(edge, face, 0., 0.)

        def uv(t):
            query = curve.Value(float(t))
            point = np.asarray(ElSLib.Parameters_s(torus, query))
            previous = np.array(old.Value(float(t)).Coord())
            return point + np.rint((previous - point) / math.tau) * math.tau

        params = np.linspace(curve.FirstParameter(), curve.LastParameter(), 33)
        for _ in range(16):
            fit = make_interp_spline(params, np.array([uv(t) for t in params]), k=3)
            mid = (params[1:] + params[:-1]) / 2
            errors = np.abs(fit(mid) - np.array([uv(t) for t in mid])).max(axis=1)
            if errors.max() < 1e-8:
                break
            params = np.sort(np.r_[params, mid[errors > 5e-9]])
        else:
            raise ValueError("Torus trim did not converge")
        knots, mult = np.unique(fit.t, return_counts=True)
        pcurve = Geom2d_BSplineCurve(
            array(Array1_gp_Pnt2d, [gp_Pnt2d(*xy) for xy in fit.c]),
            array(Array1_double, knots.tolist()), array(Array1_int, mult.tolist()), 3, False)
        distances = (surface.Value(*pcurve.Value(t).Coord()).Distance(curve.Value(t))
                     for t in np.linspace(params[0], params[-1], 1025))
        require(max(distances) < 1e-7, "Torus trim left the original edge")
        builder.UpdateEdge(edge, pcurve, face, BRep_Tool.Tolerance_s(edge))


def rebuild(source):
    """Combine three trims of one bore. Share no mutable edges with source."""
    pin = read(serialized(source))
    faces = dict(enumerate(children(pin, TopAbs_FACE), 1))
    require(len(faces) == 13, "Unexpected original pin")
    bore = (4, 6, 8)
    cylinder = BRepAdaptor_Surface(faces[4]).Cylinder()
    borders = {}
    for i in bore:
        face = faces[i]
        other = BRepAdaptor_Surface(face).Cylinder()
        require(abs(cylinder.Radius() - other.Radius()) < 1e-10 and
                cylinder.Location().Distance(other.Location()) < 1e-10 and
                cylinder.Position().Direction().IsEqual(other.Position().Direction(), 1e-10),
                "Bore surfaces do not coincide")
        for edge in children(face, TopAbs_EDGE):
            if BRep_Tool.IsClosed_s(edge, face):
                continue
            adjacent, = (j for j, f in faces.items() if i != j and
                         any(e.IsSame(edge) for e in children(f, TopAbs_EDGE)))
            if adjacent not in bore:
                borders[i, adjacent] = TopoDS.Edge(edge.Oriented(TopAbs_FORWARD))
    require(len(borders) == 5, "Unexpected bore trim")
    upper = [borders[key] for key in ((4, 2), (4, 5), (6, 5), (6, 2))]
    lower = borders[8, 10]
    joint = TopExp.LastVertex_s(upper[1])
    require(joint.IsSame(TopExp.FirstVertex_s(upper[2])), "Split trim vertex")
    a, b = (BRepAdaptor_Curve(e) for e in upper[1:3])
    point = a.Value(a.LastParameter())
    require(point.Distance(b.Value(b.FirstParameter())) < 1e-7 and
            .22 < point.Distance(BRep_Tool.Pnt_s(joint)) < BRep_Tool.Tolerance_s(joint),
            "Ambiguous replacement point")
    builder = BRep_Builder()
    builder.UpdateVertex(joint, point, 1e-6)
    ShapeFix_ShapeTolerance().SetTolerance(joint, 1e-6, TopAbs_VERTEX)
    project_trims(builder, faces[5])

    seam = BRepBuilderAPI_MakeEdge(TopExp.FirstVertex_s(lower),
                                   TopExp.FirstVertex_s(upper[0])).Edge()
    face = TopoDS_Face()
    builder.MakeFace(face, Geom_CylindricalSurface(cylinder), 1e-7)
    for (i, _), edge in borders.items():
        pc = BRep_Tool.CurveOnSurface_s(edge, faces[i], 0., 0.)
        builder.UpdateEdge(edge, pc, face, BRep_Tool.Tolerance_s(edge))
        curve = BRepAdaptor_Curve(edge)
        builder.Range(edge, face, curve.FirstParameter(), curve.LastParameter())
    right = Geom2d_Line(gp_Pnt2d(math.tau, 0), gp_Dir2d(0, 1))
    left = Geom2d_Line(gp_Pnt2d(0, 0), gp_Dir2d(0, 1))
    builder.UpdateEdge(seam, right, left, face, 1e-7)
    wire = TopoDS_Wire()
    builder.MakeWire(wire)
    for edge in [lower, seam, *(e.Reversed() for e in reversed(upper)), seam.Reversed()]:
        builder.Add(wire, edge)
    wire.Closed(True)
    builder.Add(face, wire)
    shell = TopoDS_Shell()
    builder.MakeShell(shell)
    for i, f in faces.items():
        if i not in bore:
            builder.Add(shell, f)
    builder.Add(shell, face.Reversed())
    shell.Closed(True)
    result = BRepBuilderAPI_MakeSolid(shell).Solid()
    BRepLib.SameParameter_s(result, 1e-7, False)
    return result


def envelope(solid):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(solid, box, False, False)
    return np.array([box.CornerMin().Coord(), box.CornerMax().Coord()])


def volume(solid):
    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, properties, 1e-8)
    return properties.Mass()


def validate(source, repaired):
    require(BRepCheck_Analyzer(repaired, True, False, True).IsValid(), "Invalid pin")
    require(len(list(children(repaired, TopAbs_FACE))) == 11, "Unexpected face count")
    require(max(BRep_Tool.Tolerance_s(v) for v in children(repaired, TopAbs_VERTEX)) < 2e-6,
            "Vertex tolerance not resolved")
    require(np.max(abs(envelope(source) - envelope(repaired))) < 2e-6, "Envelope changed")
    require(abs(volume(repaired) - 7.5568882) < 2e-6, "Unexpected pin volume")
    for edge in children(repaired, TopAbs_EDGE):
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        for vertex, t in [(TopExp.FirstVertex_s(edge), curve.FirstParameter()),
                          (TopExp.LastVertex_s(edge), curve.LastParameter())]:
            gap = curve.Value(t).Distance(BRep_Tool.Pnt_s(vertex))
            require(gap < 2e-6, "Endpoint gap")


def exchange(source, pin, path, verify=validate):
    writer = STEPControl_Writer()
    settings = {"write.step.schema": "AP214IS", "write.surfacecurve.mode": "1",
                "write.precision.mode": "2", "write.precision.val": "1e-6"}
    previous = {k: Interface_Static.CVal_s(k) for k in settings}
    try:
        for key, value in settings.items():
            require(Interface_Static.SetCVal_s(key, value), f"STEP setting {key}")
        require(writer.Transfer(pin, STEPControl_AsIs) == IFSelect_RetDone and
                writer.Write(str(path)) == IFSelect_RetDone, "STEP write failed")
    finally:
        for key, value in previous.items():
            Interface_Static.SetCVal_s(key, value)
    reader = STEPControl_Reader()
    require(reader.ReadFile(str(path)) == IFSelect_RetDone and reader.TransferRoots() > 0,
            "STEP read failed")
    imported, = children(reader.OneShape(), TopAbs_SOLID)
    verify(source, imported)
    return imported


def replace(assembly, old, fixed, path):
    replace_many(assembly, {PIN_INDEX: (old, fixed, validate)}, path)


def replace_many(assembly, edits, path):
    """Verify every solid after writing, including the untouched inventory."""
    require(edits and all(i in range(65695) for i in edits), "Invalid solid index")
    change = BRepTools_ReShape()
    for old, fixed, _ in edits.values():
        change.Replace(old, fixed)
    result = change.Apply(assembly, TopAbs_SOLID)
    BinTools.Write_s(result, str(path))
    output = read(str(path))
    count = 0
    for i, (a, b) in enumerate(zip(children(assembly, TopAbs_SOLID),
                                   children(output, TopAbs_SOLID), strict=True)):
        count += 1
        if i in edits:
            old, _, verify = edits[i]
            require(old.IsSame(a), f"Unexpected solid at index {i}")
            verify(a, b)
        else:
            # Reading a location may normalize a unit vector. Compare against
            # an unchanged control with the very same binary round trip.
            control = read(serialized(a))
            require(serialized(control).getbuffer() == serialized(b).getbuffer(),
                    f"Unexpected change at solid {i}")
    require(count == 65695, "Wrong assembly size")


def repair(source, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    before = digest(source)
    require(before in SOURCES, "Unrecognized S29-R BinTools input")
    phase = SOURCES[before]
    root = read(str(source))
    index = 0 if phase == "PIN" else PIN_INDEX
    original = next(s for i, s in enumerate(children(root, TopAbs_SOLID)) if i == index)
    require(abs(volume(original) - 7.59122413) < 1e-6, "Unexpected source volume")
    fixed = rebuild(original)
    validate(original, fixed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        # The STEP writer can change OCCT's per-face Checked flags in place.
        # Export a detached copy so native output does not depend on STEP.
        exchange(original, read(serialized(fixed)), work / (PIN + ".step"))
        BinTools.Write_s(fixed, str(work / (PIN + ".bin")))
        validate(original, read(str(work / (PIN + ".bin"))))
        if phase != "PIN":
            replace(root, original, fixed, work / (phase + "-PY3A-repaired.bin"))
        require(before == digest(source), "Input changed during repair")
        out.mkdir()
        for file in work.iterdir():
            file.rename(out / file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    repair(args.source, args.out)


if __name__ == "__main__":
    main()
