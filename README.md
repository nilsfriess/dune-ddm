# dune-ddm - Domain decomposition methods in Dune

## DDM-DG on ALUGrid

`TwoLevelSchwarzSolver` can be used for DG discretisations on grids with ghost cells.
The PDELab setup has to follow three rules:

1. Build the grid function space on an `AllEntitySet` (interior and ghost cells), so the
   face terms between two ranks are assembled.
2. Constrain the ghost DoFs in the test space only, with `P0ParallelGhostConstraints`.
   It asks each cell directly, so it always constrains exactly the ghosts and never an
   interior cell.
3. Pass `matrix_is_additive = false` to the solver; it makes the matrix additive itself.

ALUGrid creates one ghost element per shared face. A neighbour cell that touches a rank
across several faces therefore exists several times on that rank, and its DoFs have several
local numbers with the same global number. `TwoLevelSchwarzSolver` merges these copies
(`dune/ddm/dof_merge.hh`) before it builds the overlap. On UGGrid, nothing changes.

The example `examples/convectiondiffusiondg_ghosts.cc` (built only if dune-alugrid is
found) shows the setup and reports the duplicate DoFs:

```sh
make convectiondiffusiondg_ghosts
mpirun -np 4 ./convectiondiffusiondg_ghosts -grid.type simplex      # ALUGrid
mpirun -np 4 ./convectiondiffusiondg_ghosts -grid.type ug-simplex   # UGGrid
# unstructured mesh from unitsquare.geo (DUNE reads gmsh format 2):
gmsh -2 -format msh2 -setnumber h 0.015625 unitsquare.geo -o us.msh
mpirun -np 4 ./convectiondiffusiondg_ghosts -grid.type simplex -grid.file us.msh
# the wrong setup from rule 1, for comparison:
mpirun -np 2 ./convectiondiffusiondg_ghosts -space.entityset overlapping
```

All runs must give the same solution integral as one rank (0.574523 for the simplex grid,
0.573391 for h = 0.015625); the overlapping run does not.
