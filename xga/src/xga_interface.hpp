/* XGA header file */
#ifndef _XGA_HEADER_H
#define _XGA_HEADER_H
#include "xga_types.hpp"
#include "xga_private.hpp"

namespace XGA {

template<typename _type>
class GlobalArray {

private:

  bool prior_sync_flag, post_sync_flag;

  /**
   * synchronize group before collective operation if prior_sync_flag
   * is set;
   */
  void priorSync()
  {
    if (prior_sync_flag) {
      p_Impl->sync();
    }
    prior_sync_flag = true;
  }

  /**
   * synchronize group after collective operatin if post_sync_flag
   * is set;
   */
  void postSync()
  {
    if (post_sync_flag) {
      p_Impl->sync();
    }
    post_sync_flag = true;
  }


public:

  /**
   * Basic Constructor
   * @param[in] group home group for global array
   * @param[in] ndim dimension of global array
   * @param[in] dims dimensions of global array
   */
  GlobalArray(Group *group, int ndim, int64_t *dims)
  {
    p_ndim = ndim;
    if constexpr(std::is_same_v<_type,int>) {
      p_datatype = XGA_INT;
    } else if constexpr(std::is_same_v<_type,long>) {
      p_datatype = XGA_LONG;
    } else if constexpr(std::is_same_v<_type,long long>) {
      p_datatype = XGA_LONGLONG;
    } else if constexpr(std::is_same_v<_type,float>) {
      p_datatype = XGA_FLOAT;
    } else if constexpr(std::is_same_v<_type,double>) {
      p_datatype = XGA_DOUBLE;
    } else if constexpr(std::is_same_v<_type,std::complex<float> >) {
      p_datatype = XGA_COMPLEX;
    } else if constexpr(std::is_same_v<_type,std::complex<double> >) {
      p_datatype = XGA_DCOMPLEX;
    } else {
      //TODO: Add proper error
      //p_Impl->error("(GlobalArray) Unknown datatype",0);
    }

    p_group = group;
    
    prior_sync_flag = true;
    post_sync_flag = true;

    p_Impl = new p_GA(group, ndim, dims, p_datatype);
  };

  GlobalArray(Group *group, int ndim, int *dims)
  {
    p_ndim = ndim;
    int64_t tdims[MAXDIM];
    int i;
    for (i=0; i<ndim; i++) tdims[i] = static_cast<int64_t>(dims[i]);
    if constexpr(std::is_same_v<_type,int>) {
      p_datatype = XGA_INT;
    } else if constexpr(std::is_same_v<_type,long>) {
      p_datatype = XGA_LONG;
    } else if constexpr(std::is_same_v<_type,long long>) {
      p_datatype = XGA_LONGLONG;
    } else if constexpr(std::is_same_v<_type,float>) {
      p_datatype = XGA_FLOAT;
    } else if constexpr(std::is_same_v<_type,double>) {
      p_datatype = XGA_DOUBLE;
    } else if constexpr(std::is_same_v<_type,std::complex<float> >) {
      p_datatype = XGA_COMPLEX;
    } else if constexpr(std::is_same_v<_type,std::complex<double> >) {
      p_datatype = XGA_DCOMPLEX;
    } else {
      //TODO: Add proper error
      //p_Impl->error("(GlobalArray) Unknown datatype",0);
    }

    p_group = group;

    prior_sync_flag = true;
    post_sync_flag = true;

    p_Impl = new p_GA(group, ndim, tdims, p_datatype);
  }

  /**
   * Basic destructor
   */
  ~GlobalArray()
  {
    if (p_Impl) delete p_Impl;
  };

  /**
   * Set data distribution type
   * @param[in] distr data distribution type
   */
  void setDataDistribution(XGA::data_distribution distr)
  {
    p_Impl->setDataDistribution(distr);
  }

  /**
   * Set block sizes and processor grid for ScaLAPACK-style data
   * distribution. This is only strictly an ScaLAPACK distribution in
   * 2 dimensions but the generalization to higher dimensions is
   * straightforward
   * @param[in] dims dimensions of individual blocks
   * @param[in] prod_grid dimension of processor grid
   */
  void setBlockLayout(int64_t *dims, int *proc_grid)
  {
    p_Impl->setBlockLayout(dims, proc_grid);
  }
  void setBlockLayout(int *dims, int *proc_grid)
  {
    int64_t *tdims = new int64_t[p_ndim];
    int i;
    for (i=0; i<p_ndim; i++) tdims[i] = static_cast<int64_t>(dims[i]);
    p_Impl->setBlockLayout(tdims, proc_grid);
    delete [] tdims;
  }

  /**
   * @param[in] mapc array containing partitions along each axis
   * @param[in] nblock array containing processor decomposition
   */
  void setIrregularDistribution(int64_t *mapc, int *nblock)
  {
    p_Impl->setIrregularDistribution(mapc, nblock);
  }
  void setIrregularDistribution(int *mapc, int *nblock)
  {
    int ntot = 0;
    int i;
    for (i=0;  i<p_ndim; i++) ntot += nblock[i];
    int64_t *tmap = new int64_t[ntot];
    for (i=0; i<ntot; i++) tmap[i] = static_cast<int64_t>(mapc[i]);
    p_Impl->setIrregularDistribution(tmap, nblock);
    delete [] tmap;
  }

  /**
   * Set dimensions of array. This can be call by an existing array if clear()
   * has been called on it.
   * @param[in] ndim dimension of global array
   * @param[in] dims dimensions of global array
   */
  void setDimensions(int ndim, int64_t *dims)
  {
    if (p_Impl != NULL) {
      Environment::instance()->error("(setDimension) resetting array that"
          " is still active",0);
    }
    p_ndim = ndim;
    prior_sync_flag = true;
    post_sync_flag = true;
    p_Impl = new p_GA(p_group, ndim, dims, p_datatype);
  }
  void setDimensions(int ndim, int *dims)
  {
    //if (p_Impl != NULL) {
     //TODO: error
    //}
    int64_t tdims[MAXDIM];
    int i;
    p_ndim = ndim;
    for (i=0; i<ndim; i++) tdims[i] = static_cast<int64_t>(dims[i]);
    prior_sync_flag = true;
    post_sync_flag = true;
    p_Impl = new p_GA(p_group, ndim, tdims, p_datatype);
  }

  /**
   * Allocate resources to create global array
   */
  void allocate()
  {
    priorSync();
    p_Impl->allocate();
    postSync();
  }

  /**
   * Duplicate a new global array from an existing global array. This function
   * replicates the type, size and data layout of the old array but does not
   * initialize the data
   * @return pointer to new global array
   */
  GlobalArray* duplicate()
  {
    p_datatype = this->p_datatype;
    GlobalArray *g_ret;
    p_GA *old_impl = this->p_Impl;
    if (p_datatype == XGA_INT) {
      g_ret = new GlobalArray<int>(old_impl->p_group, old_impl->p_ndim,
          old_impl->p_dims);
    } else if (p_datatype == XGA_LONG) {
      g_ret = new GlobalArray<long>(old_impl->p_group, old_impl->p_ndim,
          old_impl->p_dims);
    } else if (p_datatype == XGA_LONGLONG) {
      g_ret = new GlobalArray<long long>(old_impl->p_group, old_impl->p_ndim,
          old_impl->p_dims);
    } else if (p_datatype == XGA_FLOAT) {
      g_ret = new GlobalArray<float>(old_impl->p_group, old_impl->p_ndim,
          old_impl->p_dims);
    } else if (p_datatype == XGA_DOUBLE) {
      g_ret = new GlobalArray<double>(old_impl->p_group, old_impl->p_ndim,
          old_impl->p_dims);
    } else if (p_datatype == XGA_COMPLEX) {
      g_ret = new GlobalArray<std::complex<float> >(old_impl->p_group,
          old_impl->p_ndim, old_impl->p_dims);
    } else if (p_datatype == XGA_DCOMPLEX) {
      g_ret = new GlobalArray<std::complex<double> >(old_impl->p_group,
          old_impl->p_ndim, old_impl->p_dims);
    } else {
      p_Impl->error("(duplicate) Unknown datatype",p_datatype);
    }

    g_ret->p_Impl = old_impl->duplicate();
    return g_ret;
  }

  /**
   * Copy contents of array B into calling array. Arrays must be same size and
   * datatype
   * @param g_b source array
   */
  void copy(GlobalArray *g_b)
  {
    priorSync();
    p_Impl->copy(g_b->p_Impl);
    postSync();
  }

  /**
   * Copy a patch of array B to a patch in the calling array. Array must be the
   * same datatype.
   * @param alo, ahi bounding indices of target patch
   * @param g_b source array
   * @param blo, bhi bounding indices of source patch
   * @param trans flag signifying whether to transpose data when copying
   */
  void copyPatch(int64_t *alo, int64_t *ahi,
      GlobalArray *g_b, int64_t *blo, int64_t *bhi, bool trans=false)
  {
    char ttrans;
    if (trans) {
      ttrans = 'Y';
    } else {
      ttrans = 'N';
    }
    priorSync();
    p_Impl->copyPatch(ttrans, alo, ahi, g_b->p_Impl, blo, bhi);
    postSync();
  }
  void copyPatch(int *alo, int *ahi,
      GlobalArray *g_b, int *blo, int *bhi, bool trans=false)
  {
    int64_t talo[MAXDIM], tahi[MAXDIM], tblo[MAXDIM], tbhi[MAXDIM];
    char ttrans;
    if (trans) {
      ttrans = 'Y';
    } else {
      ttrans = 'N';
    }
    priorSync();
    for (int i=0; i<p_ndim; i++) {
      talo[i] = static_cast<int64_t>(alo[i]);
      tahi[i] = static_cast<int64_t>(ahi[i]);
      tblo[i] = static_cast<int64_t>(blo[i]);
      tbhi[i] = static_cast<int64_t>(bhi[i]);
    }
    p_Impl->copyPatch(ttrans, talo, tahi, g_b->p_Impl, tblo, tbhi);
    postSync();
  }

  /**
   * Find block owned by processor proc
   * @param[in] proc processor being queried
   * @param[out] lo,hi lower and upper bounding indices of block
   *             owned by processor proc
   */
  void distribution(const int proc, int64_t *lo, int64_t *hi)
  {
    p_Impl->distribution(proc,lo,hi);
  }
  void distribution(const int proc, int *lo, int *hi)
  {
    int i;
    int64_t tlo[MAXDIM], thi[MAXDIM];
    p_Impl->distribution(proc,tlo,thi);
    for (i=0; i<p_ndim; i++) {
      lo[i] = static_cast<int>(tlo[i]);
      hi[i] = static_cast<int>(thi[i]);
    }
  }

  /**
   * Locate process that owns a particular array element
   * @param[in] subscript indices of element
   * @param[out] owner process that owns element indexed by subscript
   * @return false if subscript is not located in array
   */
  bool locate(const int64_t *subscript, int *owner)
  {
    return p_Impl->locate(subscript, owner);
  }
  bool locate(const int *subscript, int *owner)
  {
    int64_t tsub[MAXDIM];
    int i;
    for (i=0; i<p_ndim; i++) tsub[i] = static_cast<int64_t>(subscript[i]);
    return p_Impl->locate(tsub, owner);
  }

  /**
   * @param[in] lo,hi lower and upper indices of patch in global array
   * @param[out] map list of lower and upper indices for portion of
   *             patch the exists on each processor containing a portion
   *             of the patch. The map is constructed so that for a D
   *             dimensional global array, the first D elements are the
   *             lower indices on the first processor in proclist, the
   *             next D elements are the upper indices of the first
   *             processor in proclist, the next D elements are the
   *             lower indices for the second processor in proclist and
   *             so on.
   * @param[out] proclist list of processors containing some portion of
   *             patch
   * @param[out] np total number of processors containing some portion
   *             of the patch
   * @return false if bounds of patch are invalid
   *
   * For a block cyclic data distribution, this function returns a list
   * of blocks that cover the region, along with the lower and upper
   * indices of each block.
   */
  bool locateRegion(const int64_t *lo, const int64_t *hi,
      std::vector<int64_t> &map, std::vector<int> proclist, int *np)
  {
    return p_Impl->locateRegion(lo, hi, map, proclist, np);
  }
  bool locateRegion(const int *lo, const int *hi,
      std::vector<int> &map, std::vector<int> proclist, int *np)
  {
    int64_t tlo[MAXDIM], thi[MAXDIM];
    std::vector<int64_t> tmap;
    int i;
    for (i=0; i<p_ndim; i++) {
      tlo[i] = static_cast<int64_t>(lo[i]);
      thi[i] = static_cast<int64_t>(hi[i]);
    }
    bool ret = p_Impl->locateRegion(tlo, thi, tmap, proclist, np);
    map.clear();
    size_t size = tmap.size();
    for (i=0; i<size; i++) map.push_back(static_cast<int>(tmap[i]));
    return ret;
  }

  /**
   * Access data corresponding to a specific patch
   * @param[in] plo,phi lower and upper indices of patch
   * @param[out] rptr pointer to data
   * @param[out] ld array of strides for data
   */
  void accessPtr(int64_t *plo, int64_t *phi, void **rptr, int64_t *ld)
  {
    p_Impl->accessPtr(plo, phi, rptr, ld);
  }
  void accessPtr(int *plo, int *phi, void **rptr, int *ld)
  {
    int i;
    int64_t tlo[MAXDIM], thi[MAXDIM], tld[MAXDIM];
    tld[0] = 1;
    for (i=0; i<p_ndim; i++) {
      tlo[i] = static_cast<int64_t>(plo[i]);
      thi[i] = static_cast<int64_t>(phi[i]);
    }
    p_Impl->accessPtr(tlo, thi, rptr, tld);
    for (i=0; i<p_ndim-1; i++) {
      ld[i] = static_cast<int>(tld[i]);
    }
  }

  /**
   * Access data corresponding to a specific block
   * @param[in] index indices of block in proc grid
   * @param[out] rptr pointer to data
   * @param[out] ld array of strides for block
   */
  void accessBlockGridPtr(int *index, void **rptr, int64_t *ld)
  {
    p_Impl->accessBlockGridPtr(index, rptr, ld);
  }
  void accessBlockGridPtr(int *index, void **rptr, int *ld)
  {
    int i;
    int64_t tld[MAXDIM];
    p_Impl->accessBlockGridPtr(index, rptr, tld);
    for (i=0; i<p_ndim-1; i++) ld[i] = static_cast<int>(tld[i]);
  }

  /**
   * Return pointer to data corresponding to block indexed by idx.
   * Assume C-style ordering
   * @param[in] idx index of block
   * @param[out] rptr pointer to data
   * @param[out] ld array of strides for block
   */
  void accessBlockPtr(int idx, void **rptr, int64_t *ld)
  {
    p_Impl->accessBlockPtr(idx, rptr, ld);
  }
  void accessBlockPtr(int idx, void **rptr, int *ld)
  {
    int i;
    int64_t tld[MAXDIM];
    p_Impl->accessBlockPtr(idx, rptr, tld);
    for (i=0; i<p_ndim-1; i++) ld[i] = static_cast<int>(tld[i]);
  }

  /**
   * Return pointer to data owned by this processors
   * @param[out] rptr pointer to local data
   * @param[out] nelem number of elements owned by this processor
   */
  void accessSegmentPtr(void **rptr, int64_t *nelem)
  {
    p_Impl->accessSegmentPtr(rptr,nelem);
  }
  void accessSegmentPtr(void **rptr, int *nelem)
  {
    int64_t telem;
    p_Impl->accessSegmentPtr(rptr,&telem);
    *nelem = static_cast<int>(telem);
  }

  /**
   * Release data corresponding to a specific patch
   * @param[in] plo,phi lower and upper indices of patch
   */
  void releasePtr(int64_t *plo, int64_t *phi)
  {
    p_Impl->releasePtr(plo, phi);
  }
  void releasePtr(int *plo, int *phi)
  {
    int i;
    int64_t tlo[MAXDIM], thi[MAXDIM];
    for (i=0; i<p_ndim; i++) {
      tlo[i] = static_cast<int64_t>(plo[i]);
      thi[i] = static_cast<int64_t>(phi[i]);
    }
    p_Impl->releasePtr(tlo, thi);
  }
  void releaseUpdatePtr(int64_t *plo, int64_t *phi)
  {
    p_Impl->releaseUpdatePtr(plo, phi);
  }
  void releaseUpdatePtr(int *plo, int *phi)
  {
    int i;
    int64_t tlo[MAXDIM], thi[MAXDIM];
    for (i=0; i<p_ndim; i++) {
      tlo[i] = static_cast<int64_t>(plo[i]);
      thi[i] = static_cast<int64_t>(phi[i]);
    }
    p_Impl->releaseUpdatePtr(tlo, thi);
  }

  /**
   * Release data corresponding to a specific block
   * in the proc grid array
   * @param[in] index indices of block in proc grid
   */
  void releaseBlockGridPtr(int *index)
  {
    p_Impl->releaseBlockGridPtr(index);
  }
  void releaseUpdateBlockGridPtr(int *index)
  {
    p_Impl->releaseUpdateBlockGridPtr(index);
  }

  /**
   * Release data corresponding to a specific block indexed
   * using a C-style indexing convention
   * @param[in] index index of block
   */
  void releaseBlockPtr(int index)
  {
    p_Impl->releaseBlockPtr(index);
  }
  void releaseUpdateBlockPtr(int index)
  {
    p_Impl->releaseUpdateBlockPtr(index);
  }

  /**
   * Release data corresponding to this process
   */
  void releaseSegmentPtr()
  {
    p_Impl->releaseSegmentPtr();
  }
  void releaseUpdateSegmentPtr()
  {
    p_Impl->releaseUpdateSegmentPtr();
  }

  /**
   * Synchronize global array across all processor that are hosting
   * the array
   */
  void sync()
  {
    p_Impl->sync();
  }

  /**
   * Copy data from local buffer to global array
   * @param[in] lo,hi bounding indices of block in global array
   * @param[in] buf pointer to first element in local buffer
   * @param[in] ld strides in local buffer
   */
  void put(int64_t *lo, int64_t *hi, _type* buf, int64_t *ld)
  {
    p_Impl->put(lo, hi, buf, ld);
  }
  void put(int *lo, int *hi, _type* buf, int *ld)
  {
    int i;
    int64_t tlo[MAXDIM], thi[MAXDIM], tld[MAXDIM];
    tld[0] = 1;
    for (i=0; i<p_ndim; i++) {
      tlo[i] = static_cast<int64_t>(lo[i]);
      thi[i] = static_cast<int64_t>(hi[i]);
      if (i<p_ndim-1) tld[i] = static_cast<int64_t>(ld[i]);
    }
    p_Impl->put(tlo, thi, buf, tld);
  }

  /**
   * Copy data from global array to local buffer
   * @param[in] lo,hi bounding indices of block in global array
   * @param[in] buf pointer to first element in local buffer
   * @param[in] ld strides in local buffer
   */
  void get(int64_t *lo, int64_t *hi, _type* buf, int64_t *ld)
  {
    p_Impl->get(lo, hi, buf, ld);
  }
  void get(int *lo, int *hi, _type* buf, int *ld)
  {
    int i;
    int64_t tlo[MAXDIM], thi[MAXDIM], tld[MAXDIM];
    tld[0] = 1;
    for (i=0; i<p_ndim; i++) {
      tlo[i] = static_cast<int64_t>(lo[i]);
      thi[i] = static_cast<int64_t>(hi[i]);
      if (i<p_ndim-1) tld[i] = static_cast<int64_t>(ld[i]);
    }
    p_Impl->get(tlo, thi, buf, tld);
  }

  /**
   * Accumulate data from local buffer to global array
   * @param[in] lo,hi bounding indices of block in global array
   * @param[in] buf pointer to first element in local buffer
   * @param[in] ld strides in local buffer
   * @param[in] alpha scale factor for adding contents of buffer
   *            to global array
   */
  void acc(int64_t *lo, int64_t *hi, _type* buf, int64_t *ld, _type alpha)
  {
    _type talpha = alpha;
    p_Impl->acc(lo, hi, buf, ld, &talpha);
  }
  void acc(int *lo, int *hi, _type* buf, int *ld, _type alpha)
  {
    _type talpha = alpha;
    int i;
    int64_t tlo[MAXDIM], thi[MAXDIM], tld[MAXDIM];
    tld[0] = 1;
    for (i=0; i<p_ndim; i++) {
      tlo[i] = static_cast<int64_t>(lo[i]);
      thi[i] = static_cast<int64_t>(hi[i]);
      if (i<p_ndim-1) tld[i] = static_cast<int64_t>(ld[i]);
    }
    p_Impl->acc(tlo, thi, buf, tld, &talpha);
  }

  /**
   * Scatter values to random locations in a global array
   * @param[in] v array containing values to be scattered to array. The
   *            type of values in v must match the type of values
   *            in the global array
   * @param[in] subscript array of indices representing locations of
   *            values in global array. Each ndim locations represents
   *            the index location of one value
   * @param[in] nv number of values to scattered
   */
  void scatter(_type *v, int64_t *subscript, int64_t nv)
  {
    p_Impl->scatter(v, subscript, nv, 1);
  }
  void scatter(_type *v, int *subscript, int nv)
  {
    int64_t tnv = static_cast<int64_t>(nv);
    p_Impl->scatter(v, subscript, nv, 0);
  }

  /**
   * Gather values from random locations in a global array
   * @param[in] v array containing values gathered from array. The
   *            type of values in v must match the type of values
   *            in the global array
   * @param[in] subscript array of indices representing locations of
   *            values in global array. Each ndim locations represents
   *            the index location of one value
   * @param[in] nv number of values to gathered 
   */
  void gather(_type *v, int64_t *subscript, int64_t nv)
  {
    p_Impl->gather(v, subscript, nv, 1);
  }
  void gather(_type *v, int *subscript, int nv)
  {
    int64_t tnv = static_cast<int64_t>(nv);
    p_Impl->gather(v, subscript, tnv, 0);
  }

  /**
   * Accumulate values to random locations in a global array
   * @param[in] v array containing values to be accumulated to array. The
   *            type of values in v must match the type of values
   *            in the global array
   * @param[in] subscript array of indices representing locations of
   *            values in global array. Each ndim locations represents
   *            the index location of one value
   * @param[in] nv number of values to scattered
   * @param[in] scale scale factor to multiply each value by before being
   *            accumulated
   */
  void scatterAcc(_type *v, int64_t *subscript, int64_t nv, _type alpha)
  {
    _type talpha = alpha;
    p_Impl->scatterAcc(v, subscript, nv, &talpha, 1);
  }
  void scatterAcc(_type *v, int *subscript, int nv, _type alpha)
  {
    _type talpha = alpha;
    int64_t tnv = static_cast<int64_t>(nv);
    p_Impl->scatterAcc(v, subscript, tnv, &talpha, 0);
  }

  /**
   * Read the value at location indicated by subscript and increment b
   * the amount inc. This operation is atomic with respect to other read
   * increment operations.
   * @param[in] subscript locate of element to be read and incremented
   * @param[in] inc amount to increment element
   * @return current value of element
   */
  _type readInc(int64_t *subscript, _type inc)
  {
    _type result;
    p_Impl->readInc(subscript, &inc, &result);
    return result;
  }
  _type readInc(int *subscript, _type inc)
  {
    int i;
    int64_t tsub[MAXDIM];
    _type result;
    for (i=0; i<p_ndim; i++) tsub[i] = static_cast<int64_t>(subscript[i]);
    p_Impl->readInc(tsub, &inc, &result);
    return result;
  }

  /**
   * Set all values in the array to zero
   */
  void zero()
  {
    priorSync();
    p_Impl->zero();
    postSync();
  }

  /**
   * Fill array with a single value
   * @param value pointer to value being filled
   */
  void fill(_type value)
  {
    _type tvalue = value;
    priorSync();
    p_Impl->fill(&tvalue);
    postSync();
  }

  /**
   * Scale all elements of array
   * @param value scale factor for all elements
   */
  void scale(_type value)
  {
    _type tvalue = value;
    priorSync();
    p_Impl->scale(&tvalue);
    postSync();
  }

  /**
   * Scale all elements in a patch of an array
   * @param lo, hi bounding indices of patch
   * @param value scale factor for elements in patch
   */
  void scalePatch(int64_t *lo, int64_t *hi, _type value)
  {
    _type tvalue = value;
    priorSync();
    p_Impl->scalePatch(lo, hi, &tvalue);
    postSync();
  }
  void scalePatch(int *lo, int *hi, _type value)
  {
    _type tvalue = value;
    int64_t tlo[MAXDIM], thi[MAXDIM];
    for (int i=0; i<p_ndim; i++) {
      tlo[i] = static_cast<int64_t>(lo[i]);
      thi[i] = static_cast<int64_t>(hi[i]);
    }
    priorSync();
    p_Impl->scalePatch(tlo, thi, &tvalue);
    postSync();
  }

  /**
   * Clear internal data from allocation so code can exit cleanly
   */
  void clear()
  {
    delete p_Impl;
    p_Impl = NULL;
  }

  /**
   * remove either prior or post sync operations on next
   * collective operation
   * @param prior_sync if false, do not synchronize before collective
   * @param post_sync if false, do not synchronize after collective
   */
  void setMask(bool prior_sync, bool post_sync)
  {
    prior_sync_flag = prior_sync;
    post_sync_flag = post_sync;
  }

  /**
   * Add two global arrays to get a third array. The calling array must be the
   * same size and dimension of the two arrays in the argument list, all three
   * arrays must also be the same data type. The calling array can also be the
   * same as one of the two arrays in the argument list. The parameters alpha
   * and beta can be used to scale the arrays before performing the sum.
   *   C = alpha*A + beta*B
   * If alpha or beta are NULL, assume that the are set to 1
   * @param alpha parameter to scale array A
   * @param g_a first array in sum
   * @param beta parameter to scale array B
   * @param g_b second array in sum
   */
  void add(void *alpha, GlobalArray *g_a, void *beta, GlobalArray *g_b)
  {
    priorSync();
    p_Impl->add(alpha, g_a->p_Impl, beta, g_b->p_Impl);
    postSync();
  }

  /**
   * Add patches of two global arrays to get a new patch in a third array.
   * The calling array must be the same type as the other two arrays and
   * the dimensions of the patches must be compatible. The calling array
   * can also be the same as one of the two arrays in the argument list.
   * The parameters alpha and beta can be used to scale the patches before
   * performing the sum.
   *   C = alpha*A + beta*B
   * If alpha or beta are NULL, assume that the are set to 1
   * @param alpha parameter to scale array A
   * @param g_a first array (A) in sum
   * @param alo, ahi bounding indices of patch in array A
   * @param beta parameter to scale array B
   * @param g_b second array (B) in sum
   * @param blo, bhi bounding indices of patch in array B
   * @param clo, chi bounding indices of patch in array C
   */
  void addPatch(void* alpha, GlobalArray *g_a, int64_t *alo, int64_t *ahi,
      void* beta,  GlobalArray *g_b, int64_t *blo, int64_t *bhi,
      int64_t *clo, int64_t *chi)
  {
    priorSync();
    p_Impl->addPatch(alpha, g_a->p_Impl, alo, ahi, beta, g_b->p_Impl,
        blo, bhi, clo, chi);
    postSync();
  }
  void addPatch(void* alpha, GlobalArray *g_a, int *alo, int *ahi,
      void* beta,  GlobalArray *g_b, int *blo, int *bhi, int *clo, int *chi)
  {
    priorSync();
    int64_t aalo[MAXDIM], aahi[MAXDIM];
    int64_t bblo[MAXDIM], bbhi[MAXDIM];
    int64_t cclo[MAXDIM], cchi[MAXDIM];
    int i;
    for (i=0; i<p_ndim; i++) {
      aalo[i] = static_cast<int64_t>(alo[i]);
      aahi[i] = static_cast<int64_t>(ahi[i]);
      bblo[i] = static_cast<int64_t>(blo[i]);
      bbhi[i] = static_cast<int64_t>(bhi[i]);
      cclo[i] = static_cast<int64_t>(clo[i]);
      cchi[i] = static_cast<int64_t>(chi[i]);
    }
    p_Impl->addPatch(alpha, g_a->p_Impl, aalo, aahi, beta, g_b->p_Impl,
        bblo, bbhi, cclo, cchi);
    postSync();
  }

private:
  xga_types p_datatype = XGA_UNKNOWN;

  int p_ndim;

  p_GA *p_Impl;

  Group *p_group;

};
}
#endif
