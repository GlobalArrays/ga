# GA_REMOVED_OPTIONS
# ------------------
# Stop with an error when an option that depended on the removed in-tree ARMCI
# runtime is used. Otherwise configure would only warn about an unrecognized
# option and silently fall back to another network.
AC_DEFUN([GA_REMOVED_OPTIONS], [
m4_foreach([ga_opt], [[sockets], [openib], [mpi-spawn]], [
AS_CASE([$with_]m4_translit(m4_defn([ga_opt]), [-], [_]),
    [""|no], [],
    [AC_MSG_ERROR([--with-]m4_defn([ga_opt])[ was removed along with the in-tree ARMCI runtime; use --with-mpi-pr, --with-mpi-ts, or --with-armci=/path/to/external/armci])])
])dnl
])dnl
