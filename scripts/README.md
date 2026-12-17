Folder Contents
===============
This folder contains helper scripts run by developers and by the GitHub Actions
CI build ([.github/workflows/github_actions.yml](../.github/workflows/github_actions.yml)).
They prepare a build environment or drive a build; they are not part of the GA
build itself (for build-time and installed helpers, see [tools](../tools)).

- `install-autotools.sh`: installs the autoconf, automake and libtool versions
  GA requires. [autogen.sh](../autogen.sh) also runs it.
- `install-mpi.sh`, `install-armci-mpi.sh`, `install-sicm.sh`,
  `install-intel.sh`: install build dependencies for CI.
- `install-libfabric.sh`: installs libfabric for the OFI port (`--with-ofi`).
- `build-run.sh`: configures and builds GA (autotools or CMake) and runs the
  CI tests.
- `*.patch`, `fix_xcodebuild.sh`: fixes CI applies to tools or test sources.

Build Overview
==============
The CI build is a matrix build that combines operating systems, compilers, MPI
implementations and GA ports. For each combination, the workflow runs the
`install-*` scripts to set up dependencies under a scratch prefix, then runs
[build-run.sh](build-run.sh) with that prefix, the port, the MPI implementation
and the build system to use.
