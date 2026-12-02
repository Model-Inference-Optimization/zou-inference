#include <cuda_runtime.h>
#include "original.cuh"
#include "candidate.cuh"
#include "contiguous.cuh"
#include "cta_pair.cuh"
#include "transpose.cuh"
template<unsigned S> void launch(int variant, void* d, const float* w, unsigned m, unsigned n, const void* c, bool alpha_on, float alpha, cudaStream_t stream, int dm, int dn, int cm, int cn) {
 unsigned total=m*n, threads=256;
 unsigned grid=(total+threads-1)/threads;
 if (variant==3) grid=((total+1)/2+threads-1)/threads;
 using T=cutlass::bfloat16_t;
 if (variant==0) deep_gemm::sm120_split_k_reduce_impl<T,S><<<grid,threads,0,stream>>>((T*)d,w,m,n,dm,dn,(const T*)c,cm,cn,alpha_on,alpha);
 else if (variant==1) task3_contiguous_reduce::sm120_split_k_reduce_impl<T,S><<<grid,threads,0,stream>>>((T*)d,w,m,n,dm,dn,(const T*)c,cm,cn,alpha_on,alpha);
 else if (variant==4) task3_cta_pair_reduce::sm120_split_k_reduce_impl<T,S><<<grid,threads,0,stream>>>((T*)d,w,m,n,dm,dn,(const T*)c,cm,cn,alpha_on,alpha);
 else if (variant==5) task3_transpose_reduce::sm120_split_k_reduce_impl<T,S><<<grid,threads,0,stream>>>((T*)d,w,m,n,dm,dn,(const T*)c,cm,cn,alpha_on,alpha);
 else task3_vector_reduce::sm120_split_k_reduce_impl<T,S><<<grid,threads,0,stream>>>((T*)d,w,m,n,dm,dn,(const T*)c,cm,cn,alpha_on,alpha);
}
extern "C" int task3_reduce(int variant, int split, void* d,const float* w,unsigned m,unsigned n,const void* c,int alpha_on,float alpha,void* stream,int dm,int dn,int cm,int cn) {
 if(split==2)launch<2>(variant,d,w,m,n,c,alpha_on,alpha,(cudaStream_t)stream,dm,dn,cm,cn);
 else if(split==4)launch<4>(variant,d,w,m,n,c,alpha_on,alpha,(cudaStream_t)stream,dm,dn,cm,cn);
 else if(split==8)launch<8>(variant,d,w,m,n,c,alpha_on,alpha,(cudaStream_t)stream,dm,dn,cm,cn);
 else return -1;
 return int(cudaGetLastError());
}
