# COMEX_CHECK_MPI3_FEATURES([ACTION-IF-OK], [ACTION-IF-FAIL])
# -----------------------------------------------------------
AC_DEFUN([COMEX_CHECK_MPI3_FEATURES], [
  comex_mpich_min_ver=40200300

  # Format minimum MPICH threshold in human-readable form
  comex_min_maj=$(( comex_mpich_min_ver / 10000000 ))
  comex_min_min=$(( (comex_mpich_min_ver % 10000000) / 100000 ))
  comex_min_rev=$(( (comex_mpich_min_ver % 100000) / 1000 ))
  comex_mpich_min_human="$comex_min_maj.$comex_min_min.$comex_min_rev"

  AC_LANG_PUSH([C])
  AS_IF([test "x$comex_network" = "xMPI_PR"], [
    comex_mpich_ver_save_CPPFLAGS="$CPPFLAGS"
    CPPFLAGS="$COMEX_MP_CPPFLAGS $CPPFLAGS"

    # Detect MPI implementation and verify version thresholds
    comex_mpi_impl_desc="unknown"
    # Only Open MPI, MPICH, Cray MPICH and Intel MPI are supported; anything
    # else is "no"
    comex_mpi3_features_ok=no

    AC_PREPROC_IFELSE(
      [AC_LANG_PROGRAM([[
#include <mpi.h>
#if defined(CRAY_MPICH_VERSION)
#  error "DETECTED_CRAY_MPICH"
#elif defined(I_MPI_VERSION) || defined(I_MPI_NUMVERSION)
#  error "DETECTED_INTEL_MPI"
#elif defined(MPICH_NUMVERSION)
#  error "DETECTED_MPICH"
#elif defined(OMPI_MAJOR_VERSION)
#  error "DETECTED_OPENMPI"
#endif
      ]], [[]])],
      [comex_mpi_impl_desc="other MPI"],
      [
        AS_IF([grep "DETECTED_CRAY_MPICH" conftest.err >/dev/null 2>&1], [
          cat <<_ACEOF >conftest.$ac_ext
#include <mpi.h>
COMEX_CRAY_V1: CRAY_MPICH_VERSION
COMEX_CRAY_V2: MPICH_VERSION
_ACEOF
          comex_cray_raw=$(eval "$ac_cpp conftest.$ac_ext" 2>/dev/null | grep "^COMEX_CRAY_V")
          rm -f conftest.$ac_ext

          # Extract first X.Y(.Z...) version string (double brackets protect against M4 stripping)
          comex_cray_ver=$(printf '%s\n' "$comex_cray_raw" | sed -n 's/^COMEX_CRAY_V[[12]]:[[^0-9]]*\([[0-9]][[0-9]]*\.[[0-9]][[0-9]]*\(\.[[0-9]][[0-9]]*\)*\).*/\1/p' | head -n 1)

          AS_IF([test -n "$comex_cray_ver"], [
            comex_mpi_impl_desc="Cray MPICH $comex_cray_ver"
            comex_cray_maj=$(echo "$comex_cray_ver" | cut -d. -f1)
            comex_cray_min=$(echo "$comex_cray_ver" | cut -d. -f2)
            comex_cray_rev=$(echo "$comex_cray_ver" | cut -d. -f3)
            : ${comex_cray_maj:=0}
            : ${comex_cray_min:=0}
            : ${comex_cray_rev:=0}

            # Enforce Cray MPICH >= 9.1.0
            comex_mpi3_features_ok=yes
            AS_IF([test "$comex_cray_maj" -lt 9], [
              comex_mpi3_features_ok=no
            ], [test "$comex_cray_maj" -eq 9 && test "$comex_cray_min" -lt 1], [
              comex_mpi3_features_ok=no
            ])
          ], [
            comex_mpi_impl_desc="Cray MPICH (unknown version)"
            comex_mpi3_features_ok=no
          ])

        ], [grep "DETECTED_INTEL_MPI" conftest.err >/dev/null 2>&1], [
          # I_MPI_NUMVERSION = MAJOR*10000000 + MINOR*100000 + ...
          AC_COMPUTE_INT([comex_impi_numver], [I_MPI_NUMVERSION], [[#include <mpi.h>]], [comex_impi_numver=0])
          comex_impi_maj=$(( comex_impi_numver / 10000000 ))
          comex_impi_min=$(( (comex_impi_numver % 10000000) / 100000 ))
          comex_mpi_impl_desc="Intel MPI $comex_impi_maj.$comex_impi_min"

          # Enforce Intel MPI >= 2021.18
          comex_mpi3_features_ok=yes
          AS_IF([test "$comex_impi_maj" -lt 2021], [
            comex_mpi3_features_ok=no
          ], [test "$comex_impi_maj" -eq 2021 && test "$comex_impi_min" -lt 18], [
            comex_mpi3_features_ok=no
          ])

        ], [grep "DETECTED_MPICH" conftest.err >/dev/null 2>&1], [
          AC_COMPUTE_INT([comex_mpich_numver], [MPICH_NUMVERSION], [[#include <mpi.h>]], [comex_mpich_numver=0])
          comex_mpich_maj=$(( comex_mpich_numver / 10000000 ))
          comex_mpich_min=$(( (comex_mpich_numver % 10000000) / 100000 ))
          comex_mpich_rev=$(( (comex_mpich_numver % 100000) / 1000 ))
          comex_mpi_impl_desc="MPICH $comex_mpich_maj.$comex_mpich_min.$comex_mpich_rev"

          # Enforce MPICH > comex_mpich_min_ver
          comex_mpi3_features_ok=yes
          AS_IF([test "$comex_mpich_numver" -le "$comex_mpich_min_ver"], [
            comex_mpi3_features_ok=no
          ])

        ], [grep "DETECTED_OPENMPI" conftest.err >/dev/null 2>&1], [
          AC_COMPUTE_INT([comex_ompi_maj], [OMPI_MAJOR_VERSION], [[#include <mpi.h>]], [comex_ompi_maj=0])
          AC_COMPUTE_INT([comex_ompi_min], [OMPI_MINOR_VERSION], [[#include <mpi.h>]], [comex_ompi_min=0])
          AC_COMPUTE_INT([comex_ompi_rel], [OMPI_RELEASE_VERSION], [[#include <mpi.h>]], [comex_ompi_rel=0])
          comex_mpi_impl_desc="Open MPI $comex_ompi_maj.$comex_ompi_min.$comex_ompi_rel"

          # Enforce Open MPI >= 4.1.4
          comex_mpi3_features_ok=yes
          AS_IF([test "$comex_ompi_maj" -lt 4], [
            comex_mpi3_features_ok=no
          ], [test "$comex_ompi_maj" -eq 4 && test "$comex_ompi_min" -lt 1], [
            comex_mpi3_features_ok=no
          ], [test "$comex_ompi_maj" -eq 4 && test "$comex_ompi_min" -eq 1 && test "$comex_ompi_rel" -lt 4], [
            comex_mpi3_features_ok=no
          ])
        ])
      ]
    )

    CPPFLAGS="$comex_mpich_ver_save_CPPFLAGS"

    AC_MSG_CHECKING([for MPI version supporting MPI3 features used by ARMCI_NETWORK=MPI-PR (detected: $comex_mpi_impl_desc)])
    AC_MSG_RESULT([$comex_mpi3_features_ok])

    AS_IF([test "x$comex_mpi3_features_ok" = "xyes"], [
      ENABLE_MPI3_FEATURES=1
      AC_DEFINE([ENABLE_MPI3_FEATURES], [1], [Define to 1 if MPI-3 features are enabled.])
      $1
    ], [
      ENABLE_MPI3_FEATURES=0
      AC_DEFINE([ENABLE_MPI3_FEATURES], [0], [Define to 1 if MPI-3 features are enabled.])
      m4_default([$2], [AC_MSG_WARN([Detected $comex_mpi_impl_desc; ARMCI_NETWORK=MPI-PR recommends MPICH > $comex_mpich_min_human, Cray MPICH >= 9.1.0, Intel MPI >= 2021.18, or Open MPI >= 4.1.4; setting ENABLE_MPI3_FEATURES=0.])])
    ])
  ], [
    $1
  ])
  AC_LANG_POP([C])
])

