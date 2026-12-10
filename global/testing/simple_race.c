/* MPI progress-rank runtime: two process groups that share a progress rank
 * create and destroy GAs at the same time. On feature/pr-win this hung,
 * because the progress rank paired messages from different groups.
 *
 * The compute ranks served by each progress rank are split in two (first
 * half -> group 0, second half -> group 1), so both groups share every
 * progress rank (assumes the default packed rank layout). Group 1 starts its
 * create slightly later and destroys later.
 *
 *   mpirun -n 5 ./simple_race.x                  # 4 compute + 1 progress
 *   GA_NUM_PROGRESS_RANKS_PER_NODE=2 mpirun -n 6 ./simple_race.x
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "mpi.h"
#include "ga.h"
#include "macdecls.h"

#define NITER 1000

int main(int argc, char **argv)
{
  int me, np, i, it, mygrp = 0, grp, g_a, dims[1] = {100};
  int *list[2], n[2] = {0, 0}, g[2], npr = 1;
  char *env = getenv("GA_NUM_PROGRESS_RANKS_PER_NODE");

  MPI_Init(&argc, &argv);
  GA_Initialize();
  me = GA_Nodeid();
  np = GA_Nnodes();

  if (env && atoi(env) > 0) npr = atoi(env);
  list[0] = (int*)malloc(sizeof(int) * np);
  list[1] = (int*)malloc(sizeof(int) * np);

  /* split each progress rank's compute ranks into two halves */
  for (i = 0; i < np; i++) {
    int d = GA_Cluster_proc_nodeid(i);
    int per_pr = GA_Cluster_nprocs(d) / npr;
    int k = per_pr > 1
        && ((i - GA_Cluster_procid(d, 0)) % per_pr) >= per_pr / 2;
    list[k][n[k]++] = i;
    if (i == me) mygrp = k;
  }
  if (0 == n[0] || 0 == n[1]) {
    /* fewer than 2 compute ranks per progress rank: nothing to race */
    if (me == 0) printf("simple_race: skipped (need 2+ ranks per progress rank)\n");
    GA_Terminate();
    MPI_Finalize();
    return 0;
  }
  g[0] = GA_Pgroup_create(list[0], n[0]);
  g[1] = GA_Pgroup_create(list[1], n[1]);
  grp = g[mygrp];

  if (me == 0) {
    printf("simple_race: %d nodes, %d progress ranks/node, group sizes %d/%d\n",
           GA_Cluster_nnodes(), npr, n[0], n[1]);
    fflush(stdout);
  }

  for (it = 0; it < NITER; it++) {
    if (mygrp == 1) usleep(20 + (it * 37) % 1000);
    g_a = NGA_Create_config(C_DBL, 1, dims, "a", NULL, grp);
    if (mygrp == 1) usleep(50000);
    GA_Destroy(g_a);
    if (me == 0 && it % 100 == 0) { printf("iteration %d done\n", it); fflush(stdout); }
  }

  GA_Sync();
  if (me == 0) printf("simple_race: passed\n");
  free(list[0]);
  free(list[1]);
  GA_Terminate();
  MPI_Finalize();
  return 0;
}
