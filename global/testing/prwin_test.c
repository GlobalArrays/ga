/* MPI progress-rank runtime: create and destroy a GA repeatedly.
 *
 * Also run it with a single compute rank plus its progress rank per node:
 * the compute rank is then the only member of the group on its node, which
 * is the case that failed on feature/pr-win (comex_free could not find the
 * window), e.g.  srun -N 2 --ntasks-per-node=2 ./prwin_test.x
 */
#include <stdio.h>

#include "mpi.h"
#include "ga.h"
#include "macdecls.h"

int main(int argc, char **argv)
{
  int i, dims[1], g_a;

  MPI_Init(&argc, &argv);
  GA_Initialize();

  dims[0] = 100 * GA_Nnodes();
  for (i = 0; i < 10; i++) {
    g_a = NGA_Create(C_DBL, 1, dims, "a", NULL);
    GA_Destroy(g_a);
  }

  if (GA_Nodeid() == 0) printf("prwin_test: passed\n");
  GA_Terminate();
  MPI_Finalize();
  return 0;
}
