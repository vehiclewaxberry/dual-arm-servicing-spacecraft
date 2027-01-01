"""Repair S29-R contact cavities, the NZ supply manifold and a pin in a new copy.

    python 70_tools/repair_s29r_geometry.py --source O01.bin --out new-directory

Only accepts the specific external BinTools inputs registered below. Uses
the same optional dependencies as repair_s29r_pin. All dimensions are in mm.
"""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from OCP.BinTools import BinTools
from OCP.BOPAlgo import BOPAlgo_CheckerSI
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Ellipse
from OCP.GProp import GProp_GProps
from OCP.ShapeFix import ShapeFix_ShapeTolerance
from OCP.TopAbs import (TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_SHELL,
                        TopAbs_SOLID, TopAbs_VERTEX)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shell
from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaces
from OCP.gp import gp_Ax2, gp_Vec

import repair_s29r_pin as pin
from repair_s29r_pin import children, digest, envelope, read, require, serialized, volume

CONTACT = "CUBEADCS"
CONTACT_INDEX = 632
CONTACT_HASH = "b011add756819ce3dbc53aca97daea056598356d9d0bc44e0c114dbf8d18c0e6"
MANIFOLD = "B2_PROP_MANIFOLD_NZ"
MANIFOLD_INDEX = 35455
MANIFOLD_HASH = "435c699730b6b626c386b2c3244c70213f282103b7a412d0ccdf28c3d0ed8546"


def shells(shape):
    explorer = TopExp_Explorer(shape, TopAbs_SHELL)
    while explorer.More():
        yield TopoDS.Shell(explorer.Current())
        explorer.Next()


def area(shape):
    properties = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, properties, 1e-8)
    return properties.Mass()


def interference_count(shape):
    checker = BOPAlgo_CheckerSI()
    checker.SetNonDestructive(True)
    checker.SetRunParallel(False)
    checker.AddArgument(shape)
    checker.Perform()
    require(not checker.HasErrors(), "Self-intersection check failed")
    return sum(1 for _ in checker.DS().Interferences())


def subtract_cavities(shape):
    """Remove coincident bore caps by subtracting the original negative shells."""
    parts = []
    for shell in shells(shape):
        require(BRep_Tool.IsClosed_s(shell), "Open input shell")
        parts.append(BRepBuilderAPI_MakeSolid(shell).Solid())
    outside = [part for part in parts if volume(part) > 0.]
    voids = [part for part in parts if volume(part) < 0.]
    require(len(outside) == 1 and voids and len(voids) + 1 == len(parts),
            "Expected one outside shell and enclosed voids")
    result, = outside
    for void in voids:
        tool = void.Reversed()
        cut = BRepAlgoAPI_Cut(result, tool)
        require(cut.IsDone(), "Cavity subtraction failed")
        result, = children(cut.Shape(), TopAbs_SOLID)
    require(abs(volume(result) - volume(shape)) < 2e-6, "Material volume changed")
    require(np.max(abs(envelope(shape) - envelope(result))) < 2e-6, "Envelope changed")
    return result


def validate_contact(source, repaired):
    require(BRepCheck_Analyzer(repaired, True, False, True).IsValid(), "Invalid contact")
    shell, = shells(repaired)
    require(BRep_Tool.IsClosed_s(shell), "Open output shell")
    require(len(list(children(repaired, TopAbs_FACE))) == 46, "Unexpected contact faces")
    require(abs(volume(repaired) - volume(source)) < 2e-6, "Contact volume changed")
    require(np.max(abs(envelope(source) - envelope(repaired))) < 2e-6, "Envelope changed")
    # Each of four coincident disks occurred on both sides of the interface.
    require(abs(area(source) - area(repaired) - 8 * math.pi * .235**2) < 2e-6,
            "Unexpected area removed from contact")
    require(interference_count(repaired) == 0, "Residual contact self-interference")


def fix_contact(source):
    require(len(list(children(source, TopAbs_FACE))) == 50 and len(list(shells(source))) == 3,
            "Unexpected source contact topology")
    require(abs(volume(source) - 878.27251157) < 2e-6, "Unexpected source contact volume")
    require(interference_count(source) > 0, "Missing bore/cavity contacts")
    fixed = subtract_cavities(read(serialized(source)))
    validate_contact(source, fixed)
    return fixed


def irregular_edges(solid):
    index = EdgeFaces()
    TopExp.MapShapesAndAncestors_s(solid, TopAbs_EDGE, TopAbs_FACE, index)
    return [index.FindFromIndex(i).Size() for i in range(1, index.Extent() + 1)
            if index.FindFromIndex(i).Size() != 2]


def blank_from_faces(faces):
    """Retain the exterior and the mounting lug, excluding both bore interiors."""
    builder = BRep_Builder()
    shell = TopoDS_Shell()
    builder.MakeShell(shell)
    for number, face in enumerate(faces, 1):
        if number in (11, 12, 14, 15):
            continue
        if number in (3, 5, 6):
            # Use the original perimeter and planar support for each opening.
            forward = TopoDS.Face(face.Oriented(TopAbs_FORWARD))
            outside = TopoDS.Face(forward.EmptyCopied())
            builder.Add(outside, BRepTools.OuterWire_s(forward))
            face = TopoDS.Face(outside.Oriented(face.Orientation()))
        builder.Add(shell, face)
    require(not irregular_edges(shell), "Open outer perimeter")
    shell.Closed(True)
    blank = BRepBuilderAPI_MakeSolid(shell).Solid()
    require(BRepCheck_Analyzer(blank, True, False, True).IsValid(), "Invalid blank")
    require(abs(volume(blank) - 872.) < 2e-6, "Unexpected blank volume")
    return blank


def snap_crossing(shape):
    """Restore a shared vertex only if all incident ellipses agree on its position."""
    ends = []
    for edge in children(shape, TopAbs_EDGE):
        curve = BRepAdaptor_Curve(edge)
        for v, t in ((TopExp.FirstVertex_s(edge), curve.FirstParameter()),
                     (TopExp.LastVertex_s(edge), curve.LastParameter())):
            p = curve.Value(t)
            if p.Distance(BRep_Tool.Pnt_s(v)) > 1e-7:
                require(curve.GetType() == GeomAbs_Ellipse, "Unexpected crossing curve")
                ends.append((v, p))
    if not ends:
        return
    vertex, point = ends[0]
    require(len(ends) == 4 and all(v.IsSame(vertex) and p.Distance(point) < 1e-9
                                  for v, p in ends), "Inconsistent crossing endpoints")
    require(point.Distance(BRep_Tool.Pnt_s(vertex)) < 5e-6, "Excessive crossing movement")
    BRep_Builder().UpdateVertex(vertex, point, 1e-7)
    ShapeFix_ShapeTolerance().SetTolerance(vertex, 1e-7, TopAbs_VERTEX)


def validate_manifold(source, fixed):
    require(BRepCheck_Analyzer(fixed, True, False, True).IsValid(), "Invalid manifold")
    require(not irregular_edges(fixed), "Non-manifold bore junction")
    require(len(list(children(fixed, TopAbs_FACE))) == 13, "Unexpected manifold faces")
    require(np.max(abs(envelope(source) - envelope(fixed))) < 2e-6, "Envelope changed")
    # A radial bore ends on the axis of the through bore. Their common
    # volume is half a Steinmetz solid. Subtract the common region once.
    radius = 1.29
    delta = 8 * radius**3 / 3
    require(abs(volume(fixed) - volume(source) - delta) < 2e-6, "Bore volume mismatch")
    require(interference_count(fixed) == 0, "Self-intersecting manifold")


def fix_manifold(source):
    require(irregular_edges(source) == [3, 3], "Unexpected manifold edge incidence")
    copy = read(serialized(source))
    faces = list(children(copy, TopAbs_FACE))
    require(len(faces) == 15, "Unexpected manifold topology")
    vertical, radial = (BRepAdaptor_Surface(faces[j]) for j in (10, 11))
    require(all(ad.GetType() == GeomAbs_Cylinder for ad in (vertical, radial)),
            "Missing bore surfaces")
    through, side = vertical.Cylinder(), radial.Cylinder()
    a, b = through.Axis().Direction(), side.Axis().Direction()
    p, q = through.Location(), side.Location()
    r = through.Radius()
    require(abs(r - 1.29) < 1e-9 and abs(side.Radius() - r) < 1e-9, "Wrong bore radius")
    require(abs(a.Dot(b)) < 1e-10 and gp_Vec(p, q).Crossed(gp_Vec(a)).Magnitude() < 1e-8,
            "Bore axes do not intersect at right angles")
    require(abs(radial.FirstVParameter()) < 1e-8, "Radial bore depth changed")
    result = blank_from_faces(faces)
    # Cutter overtravel is outside the stock. Place the radial seam away
    # from the old three-face edge to avoid an ambiguous coincident trim.
    start = p.Translated(gp_Vec(a).Multiplied(-1.))
    for axis, length in ((gp_Ax2(start, a, through.Position().XDirection()), 14.),
                         (gp_Ax2(q, b, b.Crossed(a)), 6.)):
        tool = BRepPrimAPI_MakeCylinder(axis, r, length).Shape()
        cut = BRepAlgoAPI_Cut(result, tool)
        require(cut.IsDone(), "Manifold subtraction failed")
        result = cut.Shape()
    cut.SimplifyResult()
    fixed, = children(cut.Shape(), TopAbs_SOLID)
    snap_crossing(fixed)
    validate_manifold(source, fixed)
    return fixed


def repair(source, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    key = digest(source)
    single = {CONTACT_HASH: CONTACT_INDEX, MANIFOLD_HASH: MANIFOLD_INDEX}
    phase = pin.SOURCES.get(key)
    require(key in single or phase in ("O01", "SVC00"), "Unrecognized S29-R BinTools input")
    root = read(str(source))
    edits = {}
    rules = {CONTACT_INDEX: (CONTACT, fix_contact, validate_contact),
             MANIFOLD_INDEX: (MANIFOLD, fix_manifold, validate_manifold),
             pin.PIN_INDEX: (pin.PIN, pin.rebuild, pin.validate)}
    if key in single:
        original, = children(root, TopAbs_SOLID)
        index = single[key]
        _, fix, verify = rules[index]
        edits[index] = (original, fix(original), verify)
    else:
        for i, item in enumerate(children(root, TopAbs_SOLID)):
            if i in rules:
                _, fix, verify = rules[i]
                edits[i] = (item, fix(item), verify)
            if len(edits) == len(rules):
                break
        require(edits.keys() == rules.keys(), "Incomplete S29-R assembly")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        for i, (original, fixed, verify) in edits.items():
            name = rules[i][0]
            verify(original, fixed)
            pin.exchange(original, read(serialized(fixed)), work / (name + ".step"), verify)
            path = work / (name + ".bin")
            BinTools.Write_s(fixed, str(path))
            verify(original, read(str(path)))
        if key not in single:
            pin.replace_many(root, edits, work / (phase + "-repaired.bin"))
        require(digest(source) == key, "Input changed during repair")
        out.mkdir()
        for item in work.iterdir():
            item.rename(out / item.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    repair(args.source, args.out)


if __name__ == "__main__":
    main()
