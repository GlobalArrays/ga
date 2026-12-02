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

  if (GA_Nodeid() == 0) printf("win_alone: passed\n");
  GA_Terminate();
  MPI_Finalize();
  return 0;
}
