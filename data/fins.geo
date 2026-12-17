// The domain of ex9: a box with fins in the shape of candy canes on its bottom side. A cane is a straight stem, half a
// ring that bends to the right, and a short tip that points down again. In 3D, the canes are plates with this profile
// that end before the front and the back side of the box.
//
//   gmsh -2 -setnumber dim 2 fins.geo -o fins_2d.msh
//   gmsh -3 -setnumber dim 3 fins.geo -o fins_3d.msh
//
// The physical group "fins" (2) contains the elements of the fins, the group "background" (1) all others.
SetFactory("OpenCASCADE");
DefineConstant[
  dim = 2,
  size = 1 // factor for the size of all elements
];

If (dim == 2)
  canes = 7;
  width = 0.02;
Else
  canes = 3;
  width = 0.05;
EndIf
inner = 1.25 * width; // inner radius of the bend
tip = 0.12;           // length of the tip
height = 0.65;        // of the stem, without the bend
pitch = 8 * width;    // distance between two canes
first = 3.5 * width;  // left side of the first stem
depth = 0.5;          // 3D: of the box
margin = 0.1;         // 3D: between the canes and the front and back sides

// The profiles of the canes
profiles() = {};
For k In {0:canes-1}
  left = first + k * pitch;
  middle = left + width + inner; // the centre of the bend
  stem = newreg;
  Rectangle(stem) = {left, 0, 0, width, height};
  down = newreg;
  Rectangle(down) = {middle + inner, height - tip, 0, width, tip};
  outside = newreg;
  Disk(outside) = {middle, height, 0, inner + width};
  inside = newreg;
  Disk(inside) = {middle, height, 0, inner};
  lower = newreg;
  Rectangle(lower) = {left - width, height - 1, 0, 2 * inner + 4 * width, 1};
  bend() = BooleanDifference{ Surface{outside}; Delete; }{ Surface{inside, lower}; Delete; };
  profiles() += BooleanUnion{ Surface{stem}; Delete; }{ Surface{down, bend()}; Delete; };
EndFor

length = canes * pitch + 4 * width;
box = newreg;
If (dim == 2)
  Rectangle(box) = {0, 0, 0, length, 1};
  canes() = profiles();
  all() = BooleanFragments{ Surface{box}; Delete; }{ Surface{canes()}; Delete; };
Else
  Box(box) = {0, 0, 0, length, 1, depth};
  Translate {0, 0, margin} { Surface{profiles()}; }
  out() = Extrude {0, 0, depth - 2 * margin} { Surface{profiles()}; };
  canes() = Volume In BoundingBox{-1, -1, margin - 1e-3, 2 * length, 2, depth - margin + 1e-3};
  all() = BooleanFragments{ Volume{box}; Delete; }{ Volume{canes()}; Delete; };
EndIf

// Only the canes end below this height, the rest of the box reaches its top
top = height + inner + width + 1e-3;
Field[1] = Distance;
If (dim == 2)
  fins() = Surface In BoundingBox{-1, -1, -1, 2 * length, top, 1};
  background() = Surface{:};
  background() -= fins();
  Physical Surface("background", 1) = background();
  Physical Surface("fins", 2) = fins();
  sides() = Abs(Boundary{ Surface{fins()}; });
  Field[1].CurvesList = {sides()};
  Field[1].Sampling = 200;
Else
  fins() = Volume In BoundingBox{-1, -1, -1, 2 * length, top, 1};
  background() = Volume{:};
  background() -= fins();
  Physical Volume("background", 1) = background();
  Physical Volume("fins", 2) = fins();
  sides() = Abs(Boundary{ Volume{fins()}; });
  Field[1].SurfacesList = {sides()};
  Field[1].Sampling = 50;
EndIf

// Small elements at the fins, two across a stem, and larger ones away from them
Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = 0.5 * width * size;
Field[2].SizeMax = 2 * width * size;
Field[2].DistMin = 0.25 * width;
Field[2].DistMax = 7 * width;
Background Field = 2;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.MshFileVersion = 2.2; // Dune's GmshReader only reads the physical groups from this version
