# -------------------------------------------------------------
# Detect the MPI implementation and version from mpi.h and set
# ENABLE_MPI3_FEATURES (written to config.h and comex's config.h).
#
# ENABLE_MPI3_FEATURES=1 means the MPI library is recent enough to use the
# MPI-3 features GA relies on (currently: shared-memory windows, the default
# for the progress-rank runtime, GA_PR_SHM=windows). It is 1 for:
#   Open MPI    >= 4.1.4
#   MPICH       >= 4.3.0
#   Cray MPICH  >= 9.1.0
# and 0 for anything else, including MPICH derivatives such as Intel MPI and
# MVAPICH. Detection always runs; it cannot be overridden at configure time.
#
# Also sets GA_MPI_IMPL (openmpi, mpich, cray-mpich, other, unknown) and
# GA_MPI_IMPL_VERSION.
#
# The version is read by compiling (not running) a probe that embeds it as
# a string, so this also works when cross-compiling.
# Include after find_package(MPI).
# -------------------------------------------------------------

set(GA_MIN_MPI3_OMPI_VERSION      "4.1.4")
set(GA_MIN_MPI3_MPICH_VERSION     "4.3.0")
set(GA_MIN_MPI3_CRAY_MPICH_VERSION "9.1.0")

function(ga_detect_mpi_version out_impl out_version)
  set(_dir ${CMAKE_BINARY_DIR}/CMakeFiles/ga_mpi_version)
  set(_src ${_dir}/mpi_version.c)
  set(_bin ${_dir}/mpi_version.bin)
  file(WRITE ${_src} [=[
#include <mpi.h>
#define GA_STR2(x) #x
#define GA_STR(x) GA_STR2(x)
/* order matters: Cray MPICH, Intel MPI and MVAPICH also define MPICH_* */
#if defined(CRAY_MPICH_VERSION)
#  define GA_MPI_INFO "cray-mpich:" GA_STR(CRAY_MPICH_VERSION)
#elif defined(I_MPI_VERSION) || defined(MVAPICH2_VERSION) || \
      defined(MVAPICH_VERSION) || defined(MSMPI_VER)
#  define GA_MPI_INFO "other:0"
#elif defined(OMPI_MAJOR_VERSION)
#  define GA_MPI_INFO "openmpi:" GA_STR(OMPI_MAJOR_VERSION) "." \
          GA_STR(OMPI_MINOR_VERSION) "." GA_STR(OMPI_RELEASE_VERSION)
#elif defined(MPICH_NUMVERSION)
#  define GA_MPI_INFO "mpich:" GA_STR(MPICH_NUMVERSION)
#else
#  define GA_MPI_INFO "other:0"
#endif
const char ga_mpi_info[] = "INFO:ga_mpi[" GA_MPI_INFO "]";
int main(int argc, char **argv) { (void)argv; return ga_mpi_info[argc]; }
]=])

  try_compile(_ok ${_dir}/build SOURCES ${_src}
    LINK_LIBRARIES MPI::MPI_C
    COPY_FILE ${_bin}
    OUTPUT_VARIABLE _log)

  set(_impl "unknown")
  set(_ver "0")
  if(_ok)
    file(STRINGS ${_bin} _info REGEX "INFO:ga_mpi\\[[^]]*\\]" LIMIT_COUNT 1)
    if(_info MATCHES "INFO:ga_mpi\\[([^:]*):([^]]*)\\]")
      set(_impl ${CMAKE_MATCH_1})
      set(_ver ${CMAKE_MATCH_2})
    endif()
  endif()

  if(_impl STREQUAL "mpich")
    # MPICH_NUMVERSION = MAJOR*10000000 + MINOR*100000 + REVISION*1000
    #                    + release type*100 + patch (type 3 = final release)
    math(EXPR _maj "${_ver} / 10000000")
    math(EXPR _min "(${_ver} / 100000) % 100")
    math(EXPR _rev "(${_ver} / 1000) % 100")
    math(EXPR _type "(${_ver} / 100) % 10")
    set(_ver "${_maj}.${_min}.${_rev}")
    if(NOT _type EQUAL 3)
      # alpha/beta/rc: count as below the final release of the same version
      set(_ver "${_ver}.pre")
    endif()
  endif()

  set(${out_impl} ${_impl} PARENT_SCOPE)
  set(${out_version} ${_ver} PARENT_SCOPE)
endfunction()

ga_detect_mpi_version(GA_MPI_IMPL GA_MPI_IMPL_VERSION)
set(_min "")
if(GA_MPI_IMPL STREQUAL "openmpi")
  set(_min ${GA_MIN_MPI3_OMPI_VERSION})
elseif(GA_MPI_IMPL STREQUAL "mpich")
  set(_min ${GA_MIN_MPI3_MPICH_VERSION})
elseif(GA_MPI_IMPL STREQUAL "cray-mpich")
  set(_min ${GA_MIN_MPI3_CRAY_MPICH_VERSION})
endif()

set(_enable OFF)
if(_min)
  string(REPLACE ".pre" "" _base ${GA_MPI_IMPL_VERSION})
  if(_base VERSION_GREATER _min OR
     (_base VERSION_EQUAL _min AND NOT GA_MPI_IMPL_VERSION MATCHES "\\.pre$"))
    set(_enable ON)
  endif()
  set(_what "${GA_MPI_IMPL} ${GA_MPI_IMPL_VERSION}")
else()
  set(_what "${GA_MPI_IMPL}")
endif()
set(ENABLE_MPI3_FEATURES ${_enable})
if(ENABLE_MPI3_FEATURES)
  message(STATUS "MPI implementation: ${_what}: MPI-3 features enabled")
elseif(_min)
  message(STATUS "MPI implementation: ${_what}: MPI-3 features disabled, "
                 "need >= ${_min}")
else()
  message(STATUS "MPI implementation: ${_what}: MPI-3 features disabled")
endif()
