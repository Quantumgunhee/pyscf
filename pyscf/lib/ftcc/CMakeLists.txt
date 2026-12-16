# Finite-temperature coupled-cluster kernels (pyscf.ftcc). Based on kelvin (White & Chan).
add_library(ftcc SHARED ftcc_volterra.c ftcc_contract.c ftcc_thc.c)
add_dependencies(ftcc np_helper)

set_target_properties(ftcc PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})

target_link_libraries(ftcc np_helper ${BLAS_LIBRARIES} ${OPENMP_C_PROPERTIES})
