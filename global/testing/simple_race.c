/* Minimal reproducer for feature/pr-win: two process groups that share a
 * progress rank create and destroy GAs at the same time -> hang.
 *
 * The compute ranks served by each progress rank are split in two (first
 * half -> group 0, second half -> group 1), so both groups share every
 * progress rank (assumes the default packed rank layout). Group 1 starts its
 * create slightly later and destroys later
 *
 *   srun --mpi=pmix -N 1 -n 3 ./simple_race      # 2 compute + 1 progress
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <mpi.h>
#include "ga.h"
#include "macdecls.h"

int main(int argc, char **argv)
{
    int me, np, i, it, mygrp = 0, grp, g_a, dims[1] = {100};
    int list[2][256], n[2] = {0, 0}, g[2], npr = 1;

    MPI_Init(&argc, &argv);
    GA_Initialize();
    me = GA_Nodeid();
    np = GA_Nnodes();

    /* split each progress rank's compute ranks into two halves */
    for (i = 0; i < np; i++) {
        int d = GA_Cluster_proc_nodeid(i);
        int per_pr = GA_Cluster_nprocs(d) / npr;
        int k = ((i - GA_Cluster_procid(d, 0)) % per_pr) >= per_pr / 2;
        list[k][n[k]++] = i;
        if (i == me) mygrp = k;
    }
    g[0] = GA_Pgroup_create(list[0], n[0]);
    g[1] = GA_Pgroup_create(list[1], n[1]);
    grp = g[mygrp];

    if (me == 0) {
        printf("simple_race: %d nodes, %d progress ranks/node, group sizes %d/%d\n",
               GA_Cluster_nnodes(), npr, n[0], n[1]);
        fflush(stdout);
    }

    for (it = 0; it < 1000; it++) {
        if (mygrp == 1) usleep(20 + (it * 37) % 1000);
        g_a = NGA_Create_config(C_DBL, 1, dims, "a", NULL, grp);
        if (mygrp == 1) usleep(50000);
        GA_Destroy(g_a);
        if (me == 0 && it % 100 == 0) { printf("iteration %d done\n", it); fflush(stdout); }
    }

    GA_Sync();
    if (me == 0) printf("simple_race: passed\n");
    GA_Terminate();
    MPI_Finalize();
    return 0;
}
