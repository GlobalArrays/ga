#include "xga_interface.hpp"
#include "xga_group.hpp"
#include "xga_environment.hpp"
#include <iostream>

#include "test_utilities.hpp"
#define DIM 4 // 2048
#define DIM3 3
#define BLOCKDIM 2
template<typename idx_type, typename data_type>
void add_test()
{
  XGA::Environment *env = XGA::Environment::instance();
  XGA::Group *group = env->getWorldGroup();
  int rank = group->rank();
  int size = group->size();
  int wrank;
  MPI_Comm_rank(MPI_COMM_WORLD,&wrank);
  data_type alpha = static_cast<data_type>(1);
  data_type beta = static_cast<data_type>(1);
  /* Create global array */
  int ndim = 2;
  idx_type dims[2];
  dims[0] = DIM;
  dims[1] = 2*DIM;
  XGA::GlobalArray<data_type> ga(group, ndim, dims);
  ga.allocate();

  idx_type lo[2], hi[2], ld;
  if (rank == 0) {
    printf("\n Testing add on whole arrays with matching distributions\n");
  }
  ga.distribution(rank,lo,hi);
  void *vptr;
  ga.accessPtr(lo, hi, &vptr, &ld);
  /* initialize global array */
  idx_type idim = hi[0]-lo[0]+1;
  idx_type jdim = hi[1]-lo[1]+1;
  idx_type i, j;
  ga.accessSegmentPtr(&vptr, &i);
  data_type *dptr = static_cast<data_type*>(vptr);
  for (i=0; i<idim; i++) {
    for (j=0; j<jdim; j++) {
      dptr[j+jdim*i] = static_cast<data_type>((j+lo[1] + (i+lo[0])*dims[1]));
    }
  }
  ga.releasePtr(lo, hi);
  ga.sync();

  XGA::GlobalArray<data_type> gb(group,ndim,dims);
  gb.allocate();
  ga.copy(&gb);
  XGA::GlobalArray<data_type> gc(group,ndim,dims);
  gc.allocate();
  gc.add(&alpha,&ga,&beta,&gb);
  /* check that values in gc are correct */
  int ok = 1;
  int chk;
  gc.accessPtr(lo, hi, &vptr, &ld);
  dptr = static_cast<data_type*>(vptr);
  for (i=0; i<idim; i++) {
    for (j=0; j<jdim; j++) {
      if (ok && dptr[j+jdim*i] != static_cast<data_type>(2*((j+lo[1]
              + (i+lo[0])*dims[1])))) {
        printf("p[%d] Check fails for i: %d j: %d actual: %d expected: %d\n",
            wrank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+jdim*i])),
            static_cast<data_type>(2*(j+lo[1] + (i+lo[0])*dims[1])));
        ok = 0;
      }
    }
  }
  gc.releasePtr(lo, hi);
  MPI_Comm comm = group->MPIComm();
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Whole array add test PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Whole array add test FAILS\n");
  }
  gb.clear();
  gc.clear();
  if (rank == 0) {
    printf("\n Testing add on whole arrays with mismatched distributions\n");
  }
  /* create an array with a different disrtribution than ga */
  std::vector<int> part(ndim);
  factor(ndim,size,&part[0]);
  int tot = 0;
  for (i=0; i<ndim; i++) tot += part[i];
  std::vector<idx_type> map(tot);
  tot = 0;
  for (i=0; i<ndim; i++) {
    for (j=0; j<part[i]; j++) {
      map[tot] = j*dims[i]/part[i];
      if (j==0) {
        map[tot] = 0;
      } else if  (j%2 == 0) {
        map[tot]++;
      } else {
        map[tot]--;
      }
      tot++;
    }
  }
  gb.setDimensions(ndim, dims);
  gb.setIrregularDistribution(&map[0], &part[0]);
  gb.allocate();
  ga.copy(&gb);
  /* set gc with same distribution as ga */
  gc.setDimensions(ndim, dims);
  gc.allocate();
  gc.add(&alpha,&ga,&beta,&gb);
  gc.distribution(rank,lo,hi);
  idim = hi[0]-lo[0]+1;
  jdim = hi[1]-lo[1]+1;
  gc.accessPtr(lo, hi, &vptr, &ld);
  dptr = static_cast<data_type*>(vptr);
  ok = 1;
  for (i=0; i<idim; i++) {
    for (j=0; j<jdim; j++) {
      if (ok && dptr[j+jdim*i] != static_cast<data_type>(2*(j+lo[1]
              + (i+lo[0])*dims[1]))) {
        printf("p[%d] Check fails for i: %d j: %d actual: %d expected: %d\n",
            wrank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+jdim*i])),
            static_cast<data_type>(2*(j+lo[1] + (i+lo[0])*dims[1])));
        ok = 0;
      }
    }
  }
  gc.releasePtr(lo, hi);
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Whole array add with mismatched distribution test PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Whole array add with mismatched distribution test FAILS\n");
  }
  gc.zero();
  if (rank == 0) {
    printf("\n Second test of add on whole arrays with mismatched distributions\n");
  }
  gc.add(&alpha,&gb,&beta,&ga);
  gc.distribution(rank,lo,hi);
  idim = hi[0]-lo[0]+1;
  jdim = hi[1]-lo[1]+1;
  gc.accessPtr(lo, hi, &vptr, &ld);
  dptr = static_cast<data_type*>(vptr);
  ok = 1;
  for (i=0; i<idim; i++) {
    for (j=0; j<jdim; j++) {
      if (ok && dptr[j+jdim*i] != static_cast<data_type>(2*(j+lo[1]
              + (i+lo[0])*dims[1]))) {
        printf("p[%d] Check fails for i: %d j: %d actual: %d expected: %d\n",
            wrank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+jdim*i])),
            static_cast<data_type>(2*(j+lo[1] + (i+lo[0])*dims[1])));
        ok = 0;
      }
    }
  }
  gc.releasePtr(lo, hi);
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Second test of whole array add with mismatched distribution PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Second test of whole array add with mismatched distribution FAILS\n");
  }
  ga.clear();
  tot = 0;
  for (i=0; i<ndim; i++) {
    for (j=0; j<part[i]; j++) {
      map[tot] = j*dims[i]/part[i];
      if (j==0) {
        map[tot] = 0;
      } else if  (j%2 == 0) {
        map[tot]--;
      } else {
        map[tot]++;
      }
      tot++;
    }
  }
  ga.setDimensions(ndim, dims);
  ga.setIrregularDistribution(&map[0], &part[0]);
  ga.allocate();
  gb.copy(&ga);
  gc.zero();
  if (rank == 0) {
    printf("\n Third test of add on whole arrays with mismatched distributions\n");
  }
  gc.add(&alpha,&ga,&beta,&gb);
  gc.distribution(rank,lo,hi);
  idim = hi[0]-lo[0]+1;
  jdim = hi[1]-lo[1]+1;
  gc.accessPtr(lo, hi, &vptr, &ld);
  dptr = static_cast<data_type*>(vptr);
  ok = 1;
  for (i=0; i<idim; i++) {
    for (j=0; j<jdim; j++) {
      if (ok && dptr[j+jdim*i] != static_cast<data_type>(2*(j+lo[1]
              + (i+lo[0])*dims[1]))) {
        printf("p[%d] Check fails for i: %d j: %d actual: %d expected: %d\n",
            wrank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+jdim*i])),
            static_cast<data_type>(2*(j+lo[1] + (i+lo[0])*dims[1])));
        ok = 0;
      }
    }
  }
  gc.releasePtr(lo, hi);
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Third test of whole array add with mismatched distribution PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Third test of whole array add with mismatched distribution FAILS\n");
  }
  ga.clear();
  /* reset ga back to default distribution */
  ga.setDimensions(ndim, dims);
  ga.allocate();
  gb.copy(&ga);
  gb.clear();
  gc.clear();
  if (rank == 0) {
    printf("\n Testing add patch between different arrays\n");
  }
  /* test copy patch function */
  gb.setDimensions(ndim, dims);
  gb.allocate();
  ga.copy(&gb);
  gc.setDimensions(ndim, dims);
  gc.allocate();
  gc.zero();
  idx_type plo[2], phi[2];
  plo[0] = dims[0]/4;
  plo[1] = dims[1]/4;
  phi[0] = plo[0] + dims[0]/2;
  phi[1] = plo[1] + dims[1]/2;
  gc.addPatch(&alpha, &ga, plo, phi, &beta, &gb, plo, phi, plo, phi);
  /* check values in patch */
  gc.distribution(rank,lo,hi);
  bool ovrlp = true;
  for (i=0; i<ndim; i++) {
    if (hi[i] < plo[i] || lo[i] > phi[i]) ovrlp = false;
  }
  ok = 1;
  if (ovrlp) {
    for (i=0; i<ndim; i++) {
      if (plo[i] > lo[i]) lo[i] = plo[i];
      if (phi[i] < hi[i]) hi[i] = phi[i];
    }
    idim = hi[0]-lo[0]+1;
    jdim = hi[1]-lo[1]+1;
    gc.accessPtr(lo, hi, &vptr, &ld);
    dptr = static_cast<data_type*>(vptr);
    for (i=0; i<idim; i++) {
      for (j=0; j<jdim; j++) {
        if (ok && dptr[j+ld*i] != static_cast<data_type>(2*(j+lo[1]
                + (i+lo[0])*dims[1]))) {
          printf("p[%d] Check fails for i: %d j: %d actual: %d expected: %d\n",
              wrank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+ld*i])),
              static_cast<data_type>(2*(j+lo[1] + (i+lo[0])*dims[1])));
          ok = 0;
        }
      }
    }
    gc.releasePtr(lo, hi);
  }
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Add patch test between different arrays PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Add patch test between different arrays FAILS\n");
  }
  gb.clear();
  if (rank == 0) {
    printf("\n Testing add patch for arrays with different distributions\n");
  }
  tot = 0;
  for (i=0; i<ndim; i++) {
    for (j=0; j<part[i]; j++) {
      map[tot] = j*dims[i]/part[i];
      if (j==0) {
        map[tot] = 0;
      } else if  (j%2 == 0) {
        map[tot]++;
      } else {
        map[tot]--;
      }
      tot++;
    }
  }
  gb.setDimensions(ndim, dims);
  gb.setIrregularDistribution(&map[0], &part[0]);
  gb.allocate();
  ga.copy(&gb);
  gc.zero();
  gc.addPatch(&alpha, &ga, plo, phi, &beta, &gb, plo, phi, plo, phi);
  /* check values in patch */
  gc.distribution(rank,lo,hi);
  ovrlp = true;
  for (i=0; i<ndim; i++) {
    if (hi[i] < plo[i] || lo[i] > phi[i]) ovrlp = false;
  }
  ok = 1;
  if (ovrlp) {
    for (i=0; i<ndim; i++) {
      if (plo[i] > lo[i]) lo[i] = plo[i];
      if (phi[i] < hi[i]) hi[i] = phi[i];
    }
    idim = hi[0]-lo[0]+1;
    jdim = hi[1]-lo[1]+1;
    gc.accessPtr(lo, hi, &vptr, &ld);
    dptr = static_cast<data_type*>(vptr);
    for (i=0; i<idim; i++) {
      for (j=0; j<jdim; j++) {
        if (ok && dptr[j+ld*i] != static_cast<data_type>(2*(j+lo[1]
                + (i+lo[0])*dims[1]))) {
          printf("p[%d] Check fails for i: %d j: %d actual: %d expected: %d\n",
              wrank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+ld*i])),
              static_cast<data_type>(2*(j+lo[1] + (i+lo[0])*dims[1])));
          ok = 0;
        }
      }
    }
    gc.releasePtr(lo, hi);
  }
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Add patch test for different distributions PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Add patch test for different distributions FAILS\n");
  }
  if (rank == 0) {
    printf("\n Second test of add patch for arrays with different distributions\n");
  }
  gc.zero();
  gc.addPatch(&alpha, &gb, plo, phi, &beta, &ga, plo, phi, plo, phi);
  /* check values in patch */
  gc.distribution(rank,lo,hi);
  ovrlp = true;
  for (i=0; i<ndim; i++) {
    if (hi[i] < plo[i] || lo[i] > phi[i]) ovrlp = false;
  }
  ok = 1;
  if (ovrlp) {
    for (i=0; i<ndim; i++) {
      if (plo[i] > lo[i]) lo[i] = plo[i];
      if (phi[i] < hi[i]) hi[i] = phi[i];
    }
    idim = hi[0]-lo[0]+1;
    jdim = hi[1]-lo[1]+1;
    gc.accessPtr(lo, hi, &vptr, &ld);
    dptr = static_cast<data_type*>(vptr);
    for (i=0; i<idim; i++) {
      for (j=0; j<jdim; j++) {
        if (ok && dptr[j+ld*i] != static_cast<data_type>(2*(j+lo[1]
                + (i+lo[0])*dims[1]))) {
          printf("p[%d] Check fails for i: %d j: %d actual: %d expected: %d\n",
              wrank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+ld*i])),
              static_cast<data_type>(2*(j+lo[1] + (i+lo[0])*dims[1])));
          ok = 0;
        }
      }
    }
    gc.releasePtr(lo, hi);
  }
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Second add patch test for different distributions PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Second add patch test for different distributions FAILS\n");
  }
  tot = 0;
  for (i=0; i<ndim; i++) {
    for (j=0; j<part[i]; j++) {
      map[tot] = j*dims[i]/part[i];
      if (j==0) {
        map[tot] = 0;
      } else if  (j%2 == 0) {
        map[tot]--;
      } else {
        map[tot]++;
      }
      tot++;
    }
  }
  ga.setDimensions(ndim, dims);
  ga.setIrregularDistribution(&map[0], &part[0]);
  ga.allocate();
  gb.copy(&ga);
  gc.zero();
  if (rank == 0) {
    printf("\n Third test of add patch for arrays with different distributions\n");
  }
  gc.addPatch(&alpha, &ga, plo, phi, &beta, &gb, plo, phi, plo, phi);
  /* check values in patch */
  gc.distribution(rank,lo,hi);
  ovrlp = true;
  for (i=0; i<ndim; i++) {
    if (hi[i] < plo[i] || lo[i] > phi[i]) ovrlp = false;
  }
  ok = 1;
  if (ovrlp) {
    for (i=0; i<ndim; i++) {
      if (plo[i] > lo[i]) lo[i] = plo[i];
      if (phi[i] < hi[i]) hi[i] = phi[i];
    }
    idim = hi[0]-lo[0]+1;
    jdim = hi[1]-lo[1]+1;
    gc.accessPtr(lo, hi, &vptr, &ld);
    dptr = static_cast<data_type*>(vptr);
    for (i=0; i<idim; i++) {
      for (j=0; j<jdim; j++) {
        if (ok && dptr[j+ld*i] != static_cast<data_type>(2*(j+lo[1]
                + (i+lo[0])*dims[1]))) {
          printf("p[%d] Check fails for i: %d j: %d actual: %d expected: %d\n",
              wrank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+ld*i])),
              static_cast<data_type>(2*(j+lo[1] + (i+lo[0])*dims[1])));
          ok = 0;
        }
      }
    }
    gc.releasePtr(lo, hi);
  }
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Third add patch test for different distributions PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Third add patch test for different distributions FAILS\n");
  }

#if 0
  if (rank == 0) {
    printf("\n Testing patch copy on same array\n");
  }
  /* test copy patch function */
  idx_type plo1[2], phi1[2], plo2[2],phi2[2];
  plo1[0] = 0;
  plo1[1] = 0;
  phi1[0] = plo1[0] + dims[0]/2-1;
  phi1[1] = plo1[1] + dims[1]/2-1;
  plo2[0] = dims[0]/2;
  plo2[1] = dims[1]/2;
  phi2[0] = plo2[0] + dims[0]/2-1;
  phi2[1] = plo2[1] + dims[1]/2-1;
  ga.copyPatch(plo1, phi1, &ga, plo2, phi2);
  /* check values in patch */
  ga.distribution(rank,lo,hi);
  ovrlp = true;
  for (i=0; i<ndim; i++) {
    if (hi[i] < plo1[i] || lo[i] > phi1[i]) ovrlp = false;
    if (hi[i] < plo2[i] || lo[i] > phi2[i]) ovrlp = false;
  }
  ok = 1;
  if (ovrlp) {
    for (i=0; i<ndim; i++) {
      if (plo2[i] > lo[i]) lo[i] = plo2[i];
      if (phi2[i] < hi[i]) hi[i] = phi2[i];
    }
    idim = hi[0]-lo[0]+1;
    jdim = hi[1]-lo[1]+1;
  printf("p[%d] Got to 4\n",rank);
    ga.accessPtr(lo, hi, &vptr, &ld);
    dptr = static_cast<data_type*>(vptr);
  printf("p[%d] Got to 5\n",rank);
    for (i=0; i<idim; i++) {
      for (j=0; j<jdim; j++) {
        if (ok && dptr[j+ld*i] != static_cast<data_type>((j+lo[1]
                + (i+lo[0])*dims[1]))) {
          printf("p[%d] Check fails for i: %d j: %d actual: %d expected: %d\n",
              wrank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+ld*i])),
              static_cast<data_type>(j+lo[1] + (i+lo[0])*dims[1]));
          ok = 0;
        }
      }
    }
  printf("p[%d] Got to 6\n",rank);
    ga.releasePtr(lo, hi);
  }
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Patch copy test on same array PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Patch copy test on same array FAILS\n");
  }
#endif

  ga.clear();
}
int main(int argc, char **argv)
{
  XGA::Environment *env = XGA::Environment::instance(&argc,&argv);
  XGA::Group *group = env->getWorldGroup();
  int rank = group->rank();
  int size = group->size();
  if (rank == 0) {
    int64_t dims[2], dims3d[3];
    dims[0] = DIM;
    dims[1] = 2*DIM;
    dims3d[0] = DIM3;
    dims3d[1] = 2*DIM3;
    dims3d[2] = 4*DIM3;
    printf("\nTesting ADD on a 2D %d x %d matrix and a\n",dims[0],dims[1]);
    printf(" 3D %ld x %ld x %ld array",dims3d[0],dims3d[1],dims3d[2]);
    printf(" running on %d processors\n",size);
  }
  if (rank == 0) {
    printf("\nTesting ADD for ints and int64_t indices\n");
  }
  add_test<int64_t,int>();
#if 1
  if (rank == 0) {
    printf("\nTesting ADD for longs and int64_t indices\n");
  }
  add_test<int64_t,long>();
  if (rank == 0) {
    printf("\nTesting ADD for long longs and int64_t indices\n");
  }
  add_test<int64_t,long long>();
  if (rank == 0) {
    printf("\nTesting ADD for floats and int64_t indices\n");
  }
  add_test<int64_t,float>();
  if (rank == 0) {
    printf("\nTesting ADD for doubles and int64_t indices\n");
  }
  add_test<int64_t,double>();
  if (rank == 0) {
    printf("\nTesting ADD for complex floats and int64_t indices\n");
  }
  add_test<int64_t,std::complex<float> >();
  if (rank == 0) {
    printf("\nTesting ADD for complex doubles and int64_t indices\n");
  }
  add_test<int64_t,std::complex<double> >();

  if (rank == 0) {
    printf("\nTesting ADD for ints and int indices\n");
  }
  add_test<int,int>();
  if (rank == 0) {
    printf("\nTesting ADD for longs and int indices\n");
  }
  add_test<int,long>();
  if (rank == 0) {
    printf("\nTesting ADD for long longs and int indices\n");
  }
  add_test<int,long long>();
  if (rank == 0) {
    printf("\nTesting ADD for floats and int indices\n");
  }
  add_test<int,float>();
  if (rank == 0) {
    printf("\nTesting ADD for doubles and int indices\n");
  }
  add_test<int,double>();
  if (rank == 0) {
    printf("\nTesting ADD for complex floats and int indices\n");
  }
  add_test<int,std::complex<float> >();
  if (rank == 0) {
    printf("\nTesting ADD for complex doubles and int indices\n");
  }
  add_test<int,std::complex<double> >();
#endif
  if (rank == 0) {
    printf("\nCompleted all tests\n");
  }
  env->finalize();
  MPI_Finalize();
  return 0;
}
