#include "xga_interface.hpp"
#include "xga_group.hpp"
#include "xga_environment.hpp"
#include <iostream>

#include "test_utilities.hpp"
#define DIM 2048
#define DIM3 64
#define DIM4 32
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
  ga.clear();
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

  ga.clear();
  gb.clear();
  gc.clear();
  if (rank == 0) {
    printf("\n Testing add patch on 4D array\n");
  }
  idx_type dims4[4], ld4[3], plo4[4], phi4[4];
  ndim = 4;
  for (i=0; i<ndim; i++) {
    dims4[i] = DIM4;
    plo4[i] = DIM4/4;
    phi4[i] = plo4[i]+DIM4/2;
  }
  part.resize(ndim);
  factor(ndim,size,&part[0]);
  tot = 0;
  for (i=0; i<ndim; i++) tot += part[i];
  map.resize(tot);
  tot = 0;
  for (i=0; i<ndim; i++) {
    for (j=0; j<part[i]; j++) {
      map[tot] = j*dims4[i]/part[i];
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
  ga.setDimensions(ndim, dims4);
  ga.allocate();
  gb.setDimensions(ndim, dims4);
  gb.setIrregularDistribution(&map[0], &part[0]);
  gb.allocate();
  gc.setDimensions(ndim, dims4);
  gc.allocate();
  idx_type lo4[4], hi4[4];
  ga.distribution(rank,lo4,hi4);
  idim = hi4[0]-lo4[0]+1;
  jdim = hi4[1]-lo4[1]+1;
  idx_type kdim = hi4[2]-lo4[2]+1;
  idx_type ldim = hi4[3]-lo4[3]+1;
  idx_type k, l;
  ga.accessPtr(lo4, hi4, &vptr, ld4);
  dptr = static_cast<data_type*>(vptr);
  idx_type ii, jj, kk, ll;
  for (i=0; i<idim; i++) {
    ii = i + lo4[0];
    for (j=0; j<jdim; j++) {
      jj = j + lo4[1];
      for (k=0; k<kdim; k++) {
        kk = k + lo4[2];
        for (l=0; l<ldim; l++) {
          ll = l + lo4[3];
          dptr[l+k*ld4[2]+j*ld4[2]*ld4[1]+i*ld4[2]*ld4[1]*ld4[0]]
            = static_cast<data_type>(ll+kk*dims4[3]+jj*dims4[3]*dims4[2]
                +ii*dims4[3]*dims4[2]*dims4[1]);
        }
      }
    }
  }
  ga.releasePtr(lo, hi);
  ga.sync();
  ga.copy(&gb);
  gc.addPatch(&alpha, &ga, plo4, phi4, &beta, &gb, plo4, phi4, plo4, phi4);
  /* check values in patch */
  gc.distribution(rank,lo4,hi4);
  ovrlp = true;
  for (i=0; i<ndim; i++) {
    if (hi4[i] < plo4[i] || lo4[i] > phi4[i]) ovrlp = false;
  }
  ok = 1;
  if (ovrlp) {
    for (i=0; i<ndim; i++) {
      if (plo4[i] > lo4[i]) lo4[i] = plo4[i];
      if (phi4[i] < hi4[i]) hi4[i] = phi4[i];
    }
    idim = hi4[0]-lo4[0]+1;
    jdim = hi4[1]-lo4[1]+1;
    kdim = hi4[2]-lo4[2]+1;
    ldim = hi4[3]-lo4[3]+1;
    gc.accessPtr(lo4, hi4, &vptr, ld4);
    dptr = static_cast<data_type*>(vptr);
    for (i=0; i<idim; i++) {
      ii = i + lo4[0];
      for (j=0; j<jdim; j++) {
        jj = j + lo4[1];
        for (k=0; k<kdim; k++) {
          kk = k + lo4[2];
          for (l=0; l<ldim; l++) {
            ll = l + lo4[3];
            if (ok && dptr[l+k*ld4[2]+j*ld4[2]*ld4[1]+i*ld4[2]*ld4[1]*ld4[0]]
                != static_cast<data_type>(2*(ll+kk*dims4[2]+jj*dims4[2]*dims4[1]
                + ii*dims4[2]*dims4[1]*dims4[0]))) {
              printf("p[%d] Check fails for i: %ld j: %ld k: %ld + l: %ld"
                  " actual: %d expected: %d\n",
                rank,ii,jj,kk,ll,static_cast<int>(std::real(
                  dptr[l+k*ld4[2]+j*ld4[2]*ld4[1]+i*ld4[2]*ld4[1]*ld4[0]])),
                  static_cast<data_type>(2*(ll+kk*dims4[2]+jj*dims4[2]*dims4[1]
                + ii*dims4[2]*dims4[1]*dims4[0])));
              ok = 0;
            }
          }
        }
      }
    }
    gc.releasePtr(lo4, hi4);
  }
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Add patch test for 4D array PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Add patch test for 4D array FAILS\n");
  }
  if (rank == 0) {
    printf("\n Second test of add patch on 4D array\n");
  }
  tot = 0;
  for (i=0; i<ndim; i++) {
    for (j=0; j<part[i]; j++) {
      map[tot] = j*dims4[i]/part[i];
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
  ga.clear();
  ga.setDimensions(ndim, dims4);
  ga.setIrregularDistribution(&map[0], &part[0]);
  ga.allocate();
  gb.copy(&ga);
  gc.zero();
  gc.addPatch(&alpha, &ga, plo4, phi4, &beta, &gb, plo4, phi4, plo4, phi4);
  /* check values in patch */
  gc.distribution(rank,lo4,hi4);
  ovrlp = true;
  for (i=0; i<ndim; i++) {
    if (hi4[i] < plo4[i] || lo4[i] > phi4[i]) ovrlp = false;
  }
  ok = 1;
  if (ovrlp) {
    for (i=0; i<ndim; i++) {
      if (plo4[i] > lo4[i]) lo4[i] = plo4[i];
      if (phi4[i] < hi4[i]) hi4[i] = phi4[i];
    }
    idim = hi4[0]-lo4[0]+1;
    jdim = hi4[1]-lo4[1]+1;
    kdim = hi4[2]-lo4[2]+1;
    ldim = hi4[3]-lo4[3]+1;
    gc.accessPtr(lo4, hi4, &vptr, ld4);
    dptr = static_cast<data_type*>(vptr);
    for (i=0; i<idim; i++) {
      ii = i + lo4[0];
      for (j=0; j<jdim; j++) {
        jj = j + lo4[1];
        for (k=0; k<kdim; k++) {
          kk = k + lo4[2];
          for (l=0; l<ldim; l++) {
            ll = l + lo4[3];
            if (ok && dptr[l+k*ld4[2]+j*ld4[2]*ld4[1]+i*ld4[2]*ld4[1]*ld4[0]]
                != static_cast<data_type>(2*(ll+kk*dims4[2]+jj*dims4[2]*dims4[1]
                + ii*dims4[2]*dims4[1]*dims4[0]))) {
              printf("p[%d] Check fails for i: %ld j: %ld k: %ld + l: %ld"
                  " actual: %d expected: %d\n",
                rank,ii,jj,kk,ll,static_cast<int>(std::real(
                  dptr[l+k*ld4[2]+j*ld4[2]*ld4[1]+i*ld4[2]*ld4[1]*ld4[0]])),
                  static_cast<data_type>(2*(ll+kk*dims4[2]+jj*dims4[2]*dims4[1]
                + ii*dims4[2]*dims4[1]*dims4[0])));
              ok = 0;
            }
          }
        }
      }
    }
    gc.releasePtr(lo4, hi4);
  }
  MPI_Allreduce(&ok, &chk, 1, MPI_INT, MPI_PROD, comm);
  if (chk==1 && rank == 0) {
    printf("\n Second add patch test for 4D array PASSES\n");
  } else if (chk == 0 && rank == 0) {
    printf("\n Second add patch test for 4D array FAILS\n");
  }
  ga.clear();
  gb.clear();
  gc.clear();
}
int main(int argc, char **argv)
{
  XGA::Environment *env = XGA::Environment::instance(&argc,&argv);
  XGA::Group *group = env->getWorldGroup();
  int rank = group->rank();
  int size = group->size();
  if (rank == 0) {
    int64_t dims[2], dims4d[4];
    dims[0] = DIM;
    dims[1] = 2*DIM;
    dims4d[0] = DIM4;
    dims4d[1] = DIM4;
    dims4d[2] = DIM4;
    dims4d[3] = DIM4;
    printf("\nTesting ADD on a 2D %d x %d matrix and a\n",dims[0],dims[1]);
    printf(" 4D %ld x %ld x %ld x %ld array",dims4d[0],dims4d[1],dims4d[2],dims4d[3]);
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
