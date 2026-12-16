#if HAVE_CONFIG_H
#   include "config.fh"
#endif
c
c     Fortran counterpart of comm_init.c: split MPI_COMM_WORLD in two and
c     initialize GA on each half with ga_initialize_comm.
c
      program main
      implicit none
c     MPI is called directly here, so its arguments use the integer kind
c     of the MPI library (4 bytes), even when the test itself is built
c     with 8-byte default integers to match an ENABLE_I8 build of GA.
c     The communicator is passed to GA as a default integer.
      integer*4 rank, size, color, group, ierr4
      integer gcomm
#include "mp3.fh"

      call mpi_comm_size(MPI_COMM_WORLD, size, ierr4)
      call mpi_comm_rank(MPI_COMM_WORLD, rank, ierr4)
      if (rank.eq.0) then
        write(6,'(A,I4,A)') 'MPI COMM WORLD has ', size, ' processors'
      endif
      color = 1
      if (rank.lt.size/2) color = 0
      call mpi_comm_split(MPI_COMM_WORLD, color, rank, group, ierr4)
      gcomm = group
      if (rank.eq.0) write(6,'(/,A)') 'Run test on first group'
      if (color.eq.0) call comm_test(gcomm)
      call mpi_barrier(MPI_COMM_WORLD, ierr4)
      if (rank.eq.0) write(6,'(/,A)') 'Run test on second group'
      if (color.eq.1) call comm_test(gcomm)
      call mpi_comm_free(group, ierr4)
      call MP_FINALIZE()
      end


      subroutine comm_test(comm)
      implicit none
#include "mafdecls.fh"
#include "global.fh"
      integer comm
      integer DIM
      parameter (DIM=256)
      double precision buf(DIM*DIM)
      integer i, j, ii, jj, ld(1)
      integer lo(2), hi(2), dims(2)
      integer g_a, me, nprocs, prem
      logical ok

      if (.not.ga_initialize_comm(comm)) return
      if (.not.ma_init(MT_DBL, 100000, 100000))
     +    call ga_error('ma_init failed', 0)
      me = ga_nodeid()
      nprocs = ga_nnodes()
      prem = mod(me+1, nprocs)
      if (me.eq.0) then
        write(6,'(/,A,I4,A,/)') 'Running comm_test on ', nprocs,
     +      ' processors'
      endif

      g_a = ga_create_handle()
      dims(1) = DIM
      dims(2) = DIM
      call ga_set_data(g_a, 2, dims, MT_DBL)
      if (.not.ga_allocate(g_a)) call ga_error('ga_allocate failed', 0)
      call ga_zero(g_a)

c     write the block owned by the next process
      call nga_distribution(g_a, prem, lo, hi)
      ld(1) = hi(1)-lo(1)+1
      do j = lo(2), hi(2)
        jj = j-lo(2)
        do i = lo(1), hi(1)
          ii = i-lo(1)
          buf(ii+jj*ld(1)+1) = dble((i-1)*DIM+j)
        enddo
      enddo
      call nga_put(g_a, lo, hi, buf, ld)
      call ga_sync()

c     read the block owned by the previous process and check it
      prem = me-1
      if (prem.lt.0) prem = nprocs-1
      call nga_distribution(g_a, prem, lo, hi)
      ld(1) = hi(1)-lo(1)+1
      do i = 1, ld(1)*(hi(2)-lo(2)+1)
        buf(i) = 0.0d0
      enddo
      call nga_get(g_a, lo, hi, buf, ld)

      ok = .true.
      do j = lo(2), hi(2)
        jj = j-lo(2)
        do i = lo(1), hi(1)
          ii = i-lo(1)
          if (buf(ii+jj*ld(1)+1).ne.dble((i-1)*DIM+j)) then
            if (ok) then
              write(6,'(A,I4,A,I4,A,I4,A,F12.1,A,F12.1)') 'p[', me,
     +          '] Mismatch for (', i, ',', j, ') expected: ',
     +          dble((i-1)*DIM+j), ' actual: ', buf(ii+jj*ld(1)+1)
              ok = .false.
            endif
          endif
        enddo
      enddo
      if (me.eq.0 .and. ok) then
        write(6,'(A)') 'Test passed'
      else if (.not.ok) then
        write(6,'(A)') 'Test failed'
        call ga_error('comm_initf: data mismatch', me)
      endif
      if (.not.ga_destroy(g_a)) call ga_error('ga_destroy failed', 0)
      call ga_terminate()
      end
