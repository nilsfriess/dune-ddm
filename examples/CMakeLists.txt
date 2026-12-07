if (${dune-pdelab_FOUND})
   # 2d diffusion example with a high-contrast coefficient, the first example to read
   add_executable(ex0 ex0.cc)
   target_link_libraries(ex0 PUBLIC duneddm)
   target_link_dune_default_libraries(ex0)

   # 3d linear elasticity example
   add_executable(ex1 ex1.cc)
   target_link_libraries(ex1 PUBLIC duneddm)
   target_link_dune_default_libraries(ex1)

   # 2d convection-diffusion example
   add_executable(ex2 ex2.cc)
   target_link_libraries(ex2 PUBLIC duneddm)
   target_link_dune_default_libraries(ex2)
   target_compile_definitions(ex2 PRIVATE DDM_DATA_DIR="${PROJECT_SOURCE_DIR}/data")

   # 2d diffusion example with DG
   add_executable(ex3 ex3.cc)
   target_link_libraries(ex3 PUBLIC duneddm)
   target_link_dune_default_libraries(ex3)

   # 2d Helmholtz example
   add_executable(ex4 ex4.cc)
   target_link_libraries(ex4 PUBLIC duneddm)
   target_link_dune_default_libraries(ex4)

   # 2d Helmholtz example on the BP 2004 velocity model, which it reads from data/
   add_executable(ex5 ex5.cc)
   target_link_libraries(ex5 PUBLIC duneddm)
   target_link_dune_default_libraries(ex5)
   target_compile_definitions(ex5 PRIVATE DDM_DATA_DIR="${PROJECT_SOURCE_DIR}/data")

   # 3d convection-diffusion example with a swirling flow and a high-contrast coefficient
   add_executable(ex6 ex6.cc)
   target_link_libraries(ex6 PUBLIC duneddm)
   target_link_dune_default_libraries(ex6)

   # 2d Stokes example with a high-contrast viscosity, Q2-P0 elements
   add_executable(ex7 ex7.cc)
   target_link_libraries(ex7 PUBLIC duneddm)
   target_link_dune_default_libraries(ex7)
endif()
