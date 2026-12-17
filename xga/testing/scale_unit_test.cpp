#include "xga_interface.hpp"
#include "xga_group.hpp"
#include "xga_environment.hpp"
#include <iostream>

#define DIM  2048
#define DIM4 32
template<typename idx_type, typename data_type>
void scale_test()
{
  XGA::Environment *env = XGA::Environment::instance();
  XGA::Group *group = env->getWorldGroup();
  int rank = group->rank();
  int size = group->size();
  /* Create global array */
  int ndim = 2;
  idx_type dims[4];
  dims[0] = DIM;
  dims[1] = DIM;
  XGA::GlobalArray<data_type> ga(group, ndim, dims);
  ga.allocate();

  if (rank == 0) {
    printf("\n Testing scale on whole array\n");
  }
  idx_type lo[4], hi[4], ld;
  ga.distribution(rank,lo,hi);
  void *vptr;
  ga.accessPtr(lo, hi, &vptr, &ld);
  data_type *dptr = reinterpret_cast<data_type*>(vptr);
  /* initialize global array with zero values */
  idx_type idim = hi[0]-lo[0]+1;
  idx_type jdim = hi[1]-lo[1]+1;
  idx_type i, j, ii, jj;
  for (i=0; i<idim; i++) {
    ii = i+lo[0];
    for (j=0; j<jdim; j++) {
      jj = j+lo[1];
      dptr[j+jdim*i] = static_cast<data_type>(jj+ii*dims[1]);
    }
  }
  ga.releasePtr(lo, hi);
  ga.sync();
  data_type two = static_cast<data_type>(2);
  ga.scale(two);
  int ok = 1;
  int chk;
  for (i=0; i<idim; i++) {
    ii = i+lo[0];
    for (j=0; j<jdim; j++) {
      jj = j+lo[1];
      if (ok && dptr[j+jdim*i] != static_cast<data_type>(2*(jj+ii*dims[1]))) {
        printf("p[%d] Check fails for i: %ld j: %ld actual: %d expected: %d\n",
            rank,i+lo[0],j+lo[1],static_cast<int>(std::real(dptr[j+jdim*i])),
            2*(jj+ii*dims[1]));
        ok = 0;
      }
    }
  }

  MPI_Comm comm = group->MPIComm();
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Scale test PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Scale test FAILS\n");
  }
  if (rank == 0) {
    printf("\n Testing scale on array patch\n");
  }
  idx_type plo[4], phi[4];
  plo[0] = dims[0]/4;
  phi[0] = plo[0]+dims[0]/2;
  plo[1] = dims[1]/4;
  phi[1] = plo[1]+dims[1]/2;
  ga.scalePatch(plo, phi, two);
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
    ga.accessPtr(lo, hi, &vptr, &ld);
    dptr = static_cast<data_type*>(vptr);
    for (i=0; i<idim; i++) {
      ii = i + lo[0];
      for (j=0; j<jdim; j++) {
        jj = j + lo[1];
        if (ok && dptr[j+ld*i] != static_cast<data_type>(4*(jj+ii*dims[1]))) {
          printf("p[%d] Check fails for i: %ld j: %ld actual: %d expected: %d\n",
              rank,ii,jj,static_cast<int>(std::real(dptr[j+ld*i])),
              4*(jj+ii*dims[1]));
          ok = 0;
        }
      }
    }
    ga.releasePtr(lo, hi);
  }
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Scale patch test PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Scale patch test FAILS\n");
  }
  ga.clear();
  if (rank == 0) {
    printf("\n Testing scale patch on 4D array\n");
  }
  ndim = 4;
  dims[0] = DIM4;
  dims[1] = DIM4;
  dims[2] = DIM4;
  dims[3] = DIM4;
  ga.setDimensions(ndim, dims);
  ga.allocate();
  idx_type k, l, kk, ll;
  /* initialize array */
  printf("p[%d] Got to 1\n",rank);
  ga.distribution(rank,lo,hi);
  ga.accessPtr(lo, hi, &vptr, &ld);
  dptr = reinterpret_cast<data_type*>(vptr);
  /* initialize global array with zero values */
  idim = hi[0]-lo[0]+1;
  jdim = hi[1]-lo[1]+1;
  idx_type kdim = hi[2]-lo[2]+1;
  idx_type ldim = hi[3]-lo[3]+1;
  printf("p[%d] Got to 2\n",rank);
  for (i=0; i<idim; i++) {
    ii = i+lo[0];
    for (j=0; j<jdim; j++) {
      jj = j + lo[1];
      for (k=0; k<kdim; k++) {
        kk = k+lo[2];
        for (l=0; l<ldim; l++) {
          ll = l+lo[3];
          dptr[l+ldim*k+ldim*kdim*j+ldim*kdim*jdim*i]
            = static_cast<data_type>(ll+kk*dims[3]+jj*dims[3]*dims[2]
                +ii*dims[3]*dims[2]*dims[1]);
        }
      }
    }
  }
  ga.releasePtr(lo, hi);
  printf("p[%d] Got to 3\n",rank);
  ga.sync();
  for (i=0; i<ndim; i++) {
    plo[i] = dims[i]/4;
    phi[i] = plo[i]+dims[i]/2;
  }
  printf("p[%d] Got to 4\n",rank);
  ga.scalePatch(plo, phi, two);
  printf("p[%d] Got to 5\n",rank);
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
    kdim = hi[2]-lo[2]+1;
    ldim = hi[3]-lo[3]+1;
    idx_type ld3[3];
    ga.accessPtr(lo, hi, &vptr, ld3);
    dptr = static_cast<data_type*>(vptr);
    for (i=0; i<idim; i++) {
      ii = i + lo[0];
      for (j=0; j<jdim; j++) {
        jj = j + lo[1];
        for (k=0; k<kdim; k++) {
          kk = k + lo[2];
          for (l=0; l<ldim; l++) {
            ll = l + lo[3];
            if (ok && dptr[l+k*ld3[2]+j*ld3[2]*ld3[1]+i*ld3[2]*ld3[1]*ld3[0]]
                != static_cast<data_type>(2*(ll+kk*dims[3]+jj*dims[3]*dims[2]
                    +ii*dims[3]*dims[2]*dims[1]))) {
              printf("p[%d] Check fails for i: %ld j: %ld k: %ld l: %ld"
                  " actual: %d expected: %d\n",
                  rank,ii,jj,kk,ll,static_cast<int>(std::real(dptr[l+k*ld3[2]
                      +j*ld3[2]*ld3[1]+i*ld3[2]*ld3[1]*ld3[0]])),
                  2*(ll+kk*dims[3]+jj*dims[3]*dims[2]
                    +ii*dims[3]*dims[2]*dims[1]));
              ok = 0;
            }
          }
        }
      }
    }
    ga.releasePtr(lo, hi);
  }
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Scale patch test on 4D array PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Scale patch test on 4D array FAILS\n");
  }
    
}

int main(int argc, char **argv)
{
  XGA::Environment *env = XGA::Environment::instance(&argc,&argv);
  XGA::Group *group = env->getWorldGroup();
  int rank = group->rank();
  int size = group->size();
  if (rank == 0) {
    int64_t dims[2];
    dims[0] = DIM;
    dims[1] = DIM;
    printf("\nTesting SCALE on a  %d x %d matrix",dims[0],dims[1]);
    printf(" running on %d processors\n",size);
  }
  if (rank == 0) {
    printf("\nTesting SCALE for ints and int64_t indices\n");
  }
  scale_test<int64_t,int>();
  if (rank == 0) {
    printf("\nTesting SCALE for longs and int64_t indices\n");
  }
  scale_test<int64_t,long>();
  if (rank == 0) {
    printf("\nTesting SCALE for long longs and int64_t indices\n");
  }
  scale_test<int64_t,long long>();
  if (rank == 0) {
    printf("\nTesting SCALE for floats and int64_t indices\n");
  }
  scale_test<int64_t,float>();
  if (rank == 0) {
    printf("\nTesting SCALE for doubles and int64_t indices\n");
  }
  scale_test<int64_t,double>();
  if (rank == 0) {
    printf("\nTesting SCALE for complex floats and int64_t indices\n");
  }
  scale_test<int64_t,std::complex<float> >();
  if (rank == 0) {
    printf("\nTesting SCALE for complex doubles and int64_t indices\n");
  }
  scale_test<int64_t,std::complex<double> >();
  if (rank == 0) {
    printf("\nTesting SCALE for ints and int indices\n");
  }
  scale_test<int,int>();
  if (rank == 0) {
    printf("\nTesting SCALE for longs and int indices\n");
  }
  scale_test<int,long>();
  if (rank == 0) {
    printf("\nTesting SCALE for long longs and int indices\n");
  }
  scale_test<int,long long>();
  if (rank == 0) {
    printf("\nTesting SCALE for floats and int indices\n");
  }
  scale_test<int,float>();
  if (rank == 0) {
    printf("\nTesting SCALE for doubles and int indices\n");
  }
  scale_test<int,double>();
  if (rank == 0) {
    printf("\nTesting SCALE for complex floats and int indices\n");
  }
  scale_test<int,std::complex<float> >();
  if (rank == 0) {
    printf("\nTesting SCALE for complex doubles and int indices\n");
  }
  scale_test<int,std::complex<double> >();
  env->finalize();
  MPI_Finalize();
  return 0;
}
