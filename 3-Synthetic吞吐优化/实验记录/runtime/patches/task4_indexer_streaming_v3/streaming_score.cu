// Isolated SM120 exact FP8 scoring + local top512. No framework mutation.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <string>
#include <deep_gemm/common/sm120_utils.cuh>
#include <deep_gemm/mma/sm120.cuh>

namespace task4_streaming_v3 {
constexpr int THREADS=256, HEADS=64, DIM=128, TILE=128, TOP=512;
struct SelectStorage {unsigned counts[256],prefix;int remaining,quota;unsigned long long ties;int bad;};
template<int CHUNK> struct Storage {
 struct Stage {alignas(1024) uint8_t q[HEADS*DIM];uint8_t kv[TILE*DIM];float scales[TILE],weights[HEADS];};
 union {Stage stage;SelectStorage selection;};
 float scores[CHUNK];
};
// FP32 finite numeric ordering, with -0/+0 canonicalized. No score arithmetic changes.
__device__ __forceinline__ unsigned ordered(float v){
 unsigned u=__float_as_uint(v);if((u&0x7fffffff)==0)u=0;
 return (u&0x80000000)?~u:(u^0x80000000);
}
__device__ __forceinline__ bool matches(unsigned key,unsigned prefix,unsigned mask){return (key&mask)==prefix;}
__device__ __forceinline__ unsigned descending_cutoff(SelectStorage& s,const float* vals,int count){
 const int tid=threadIdx.x;
 if(tid==0){s.prefix=0;s.remaining=TOP;}__syncthreads();
 #pragma unroll
 for(int pass=0;pass<4;++pass){
  const int shift=24-8*pass;const unsigned mask=pass?0xffffffffu<<(32-8*pass):0;
  s.counts[tid]=0;__syncthreads();
  for(int j=tid;j<count;j+=THREADS){
   unsigned k=ordered(vals[j]);bool active=matches(k,s.prefix,mask);unsigned bucket=active?((k>>shift)&255):256;
   // Aggregate equal buckets within each warp; avoids32 serialized atomics for common exponent bytes/ties.
   unsigned peers=__match_any_sync(0xffffffffu,bucket);
   if(active&&(tid&31)==__ffs(peers)-1)atomicAdd(s.counts+bucket,unsigned(__popc(peers)));
  }
  __syncthreads();
  if(tid==0){int greater=0;for(int bin=255;bin>=0;--bin){int c=s.counts[bin];if(greater+c>=s.remaining){s.prefix|=unsigned(bin)<<shift;s.remaining-=greater;break;}greater+=c;}}
  __syncthreads();
 }
 return s.prefix;
}
__device__ __forceinline__ int swizzle(int offset){return offset ^ ((offset>>3)&0x70);}
__device__ __forceinline__ void copy16(void* dst,const void*src){
  uint32_t d=uint32_t(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"::"r"(d),"l"(src):"memory");
}
__device__ __forceinline__ void wait(){asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;":::"memory");}

template<int CHUNK>
__global__ __launch_bounds__(THREADS,1) void score_top512(
 const uint8_t* q,const uint8_t*kv,const float* scales,const float*weights,
 const uint32_t*starts,const uint32_t*ends,float*values,int*indices,
 uint32_t m,uint32_t n,uint32_t splits,uint32_t max_width,float*debug,int*status){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=1200
 using namespace deep_gemm;using namespace deep_gemm::mma::sm120;
 __shared__ Storage<CHUNK> st;
 const int row=blockIdx.x, split=blockIdx.y,tid=threadIdx.x;
 const int warp=tid/32,lane=tid%32,g=lane/4,t=lane%4;
 const uint32_t row_start=min(starts[row],n),row_end=min(ends[row],n);
 const uint32_t begin=(row_start/4)*4+uint32_t(split*CHUNK);
 if(tid==0&&(starts[row]>ends[row]||ends[row]>n||uint64_t(ends[row])-starts[row]>max_width))atomicOr(status+row,2);
 // Empty fixed-workspace splits and production short rows do not need scoring.
 if(begin>=row_end||uint64_t(begin)+CHUNK<=row_start||(!debug&&row_end>=row_start&&row_end-row_start<=TOP)){
  for(int j=tid;j<TOP;j+=THREADS){uint64_t o=(uint64_t(row)*splits+split)*TOP+j;values[o]=-CUDART_INF_F;indices[o]=-1;}
  if(debug)for(int j=tid;j<CHUNK;j+=THREADS)debug[(uint64_t(row)*splits+split)*CHUNK+j]=-CUDART_INF_F;
  return;
 }
 // All global accesses are bounded. Invisible scores remain -Inf.
 for(int i=tid;i<CHUNK;i+=THREADS)st.scores[i]=-CUDART_INF_F;
 for(int v=tid;v<HEADS*DIM/16;v+=THREADS)
  copy16(st.stage.q+swizzle(v*16),q+uint64_t(row)*HEADS*DIM+v*16);
 if(tid<HEADS)st.stage.weights[tid]=weights[uint64_t(row)*HEADS+tid];
 wait();__syncthreads();
 for(int tile=0;tile<CHUNK/TILE;++tile){
  const uint32_t kb=begin+tile*TILE;
  if(kb<row_end && kb+TILE>row_start){
   for(int v=tid;v<TILE*DIM/16;v+=THREADS){
    const uint32_t key=kb+uint32_t(v/8);
    const int byte=(v%8)*16;
    uint8_t* dst=st.stage.kv+swizzle(v*16);
    if(key<n)copy16(dst,kv+uint64_t(key)*DIM+byte);
    else *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
   }
   if(tid<TILE)st.stage.scales[tid]=kb+tid<n?scales[kb+tid]:0.f;
   wait();__syncthreads();
   const float scale0=st.stage.scales[warp*16+g],scale1=st.stage.scales[warp*16+g+8];
   sm120::SwizzleContext<128> ac;ac.init((lane&7)+((lane>>3)&1)*8+warp*16,DIM);
   uint32_t af[4][4];
   #pragma unroll
   for(int k=0;k<4;++k)sm120::load_a_fragment<128>(af[k],reinterpret_cast<char*>(st.stage.kv),ac,lane,k,32);
   float p0=0.f,p1=0.f;
   #pragma unroll
   for(int nt=0;nt<8;++nt){
    float d[4]={0,0,0,0};sm120::SwizzleContext<128> bc;bc.init((lane&7)+nt*8,DIM);
    #pragma unroll
    for(int k=0;k<4;k+=2){
     uint32_t bp[4];sm120::load_b_per_ntile_x4<128>(bp,reinterpret_cast<char*>(st.stage.q),bc,lane,k,32);
     uint32_t b0[2]={bp[0],bp[1]},b1[2]={bp[2],bp[3]};
     fp8_mma(d,af[k],b0);fp8_mma(d,af[k+1],b1);
    }
    const int h=nt*8+t*2;float w0=st.stage.weights[h],w1=st.stage.weights[h+1];
    p0+=fmaxf(d[0],0.f)*w0+fmaxf(d[1],0.f)*w1;
    p1+=fmaxf(d[2],0.f)*w0+fmaxf(d[3],0.f)*w1;
   }
   float v0=p0*scale0,v1=p1*scale1;
   #pragma unroll
   for(int j=0;j<2;++j){v0+=__shfl_xor_sync(0xffffffffu,v0,1<<j);v1+=__shfl_xor_sync(0xffffffffu,v1,1<<j);}
   const uint32_t key0=kb+warp*16+g,key1=key0+8;
   if(t==0){
    if(key0>=row_start && key0<row_end){st.scores[tile*TILE+warp*16+g]=v0;if(!isfinite(v0))atomicOr(status+row,1);}
    if(key1>=row_start && key1<row_end){st.scores[tile*TILE+warp*16+g+8]=v1;if(!isfinite(v1))atomicOr(status+row,1);}
   }
   __syncthreads();
  }
 }
 if(debug){for(int i=tid;i<CHUNK;i+=THREADS)debug[(uint64_t(row)*splits+split)*CHUNK+i]=st.scores[i];}
 // Selection never writes dense scores. Four-byte radix cutoff avoids full local sorting.
 const unsigned cutoff=descending_cutoff(st.selection,st.scores,CHUNK);
 if(tid==0)st.selection.ties=0;
 for(int j=tid;j<TOP;j+=THREADS){const uint64_t o=(uint64_t(row)*splits+split)*TOP+j;values[o]=-CUDART_INF_F;indices[o]=-1;}
 __syncthreads();
 for(int j=tid;j<CHUNK;j+=THREADS){const uint32_t key=begin+j;bool greater=key>=row_start&&key<row_end&&ordered(st.scores[j])>cutoff;unsigned group=__ballot_sync(0xffffffffu,greater);if((tid&31)==0&&group)atomicAdd(&st.selection.ties,(unsigned long long)__popc(group));}
 __syncthreads();
 if(tid==0){st.selection.quota=TOP-int(st.selection.ties);st.selection.ties=0;}
 __syncthreads();
 // Warp-aggregated reservations compact qualifying entries directly.
 // Ties may be an arbitrary subset, matching the score-only topK contract.
 if(tid==0){st.selection.ties=0;st.selection.remaining=0;}__syncthreads();
 for(int j=tid;j<CHUNK;j+=THREADS){
  const uint32_t key=begin+j;const bool valid=key>=row_start&&key<row_end;
  const unsigned k=ordered(st.scores[j]);bool keep=valid&&k>cutoff;
  const unsigned eq=__ballot_sync(0xffffffffu,valid&&k==cutoff);unsigned eqbase=0;
  if((tid&31)==0&&eq)eqbase=atomicAdd(&st.selection.ties,(unsigned long long)__popc(eq));
  eqbase=__shfl_sync(0xffffffffu,eqbase,0);
  const unsigned lanemask=(1u<<(tid&31))-1u;
  keep|=valid&&k==cutoff&&eqbase+__popc(eq&lanemask)<unsigned(st.selection.quota);
  const unsigned mask=__ballot_sync(0xffffffffu,keep);int outbase=0;
  if((tid&31)==0&&mask)outbase=atomicAdd(&st.selection.remaining,__popc(mask));
  outbase=__shfl_sync(0xffffffffu,outbase,0);
  if(keep){const unsigned rank=outbase+__popc(mask&lanemask);if(rank<TOP){uint64_t dst=(uint64_t(row)*splits+split)*TOP+rank;values[dst]=st.scores[j];indices[dst]=int(key-row_start);}}
 }
#endif
}
__global__ void merge512(const float* values,const int*ids,const uint32_t*starts,const uint32_t*ends,
 int*out,int*status,uint32_t m,uint32_t n,uint32_t splits){
 const int row=blockIdx.x,tid=threadIdx.x;const int width=splits*TOP;
 __shared__ SelectStorage s;const float*vals=values+uint64_t(row)*width;const int*ii=ids+uint64_t(row)*width;
 const uint32_t start=min(starts[row],n),end=min(ends[row],n),len=end>=start?end-start:0;
 if(len<=TOP){for(int j=tid;j<TOP;j+=THREADS)out[uint64_t(row)*TOP+j]=uint32_t(j)<len?j:-1;return;}
 for(int j=tid;j<TOP;j+=THREADS)out[uint64_t(row)*TOP+j]=-1;
 const unsigned cutoff=descending_cutoff(s,vals,width);
 if(tid==0){s.remaining=0;s.ties=0;s.bad=0;}__syncthreads();
 for(int j=tid;j<width;j+=THREADS){unsigned group=__ballot_sync(0xffffffffu,ii[j]>=0&&ordered(vals[j])>cutoff);if((tid&31)==0&&group)atomicAdd(&s.remaining,__popc(group));}
 __syncthreads();if(tid==0){s.quota=TOP-s.remaining;s.remaining=0;}__syncthreads();
 // All warps make the same number of iterations, including partial final stripes.
 for(int base=0;base<width;base+=THREADS){
  int j=base+tid;bool valid=j<width&&ii[j]>=0;unsigned k=valid?ordered(vals[j]):0;
  bool keep=valid&&k>cutoff;const unsigned eq=__ballot_sync(0xffffffffu,valid&&k==cutoff);unsigned eqbase=0;
  if((tid&31)==0&&eq)eqbase=atomicAdd(&s.ties,(unsigned long long)__popc(eq));eqbase=__shfl_sync(0xffffffffu,eqbase,0);
  unsigned lanemask=(1u<<(tid&31))-1u;keep|=valid&&k==cutoff&&eqbase+__popc(eq&lanemask)<unsigned(s.quota);
  const unsigned mask=__ballot_sync(0xffffffffu,keep);int outbase=0;if((tid&31)==0&&mask)outbase=atomicAdd(&s.remaining,__popc(mask));outbase=__shfl_sync(0xffffffffu,outbase,0);
  if(keep){int rank=outbase+__popc(mask&lanemask);if(rank<TOP)out[uint64_t(row)*TOP+rank]=ii[j];}
 }
 __syncthreads();if(tid==0&&s.remaining!=TOP)atomicOr(status+row,4);
}
}
namespace {thread_local std::string last_error;}
extern "C" const char* task4_streaming_v3_error(){return last_error.c_str();}
extern "C" int task4_streaming_v3_score(void*q,void*kv,void*scales,void*weights,void*starts,void*ends,void*vals,void*ids,void*status,
 uint32_t m,uint32_t n,uint32_t splits,uint32_t chunk,uint32_t max_width,uint64_t stream){
 using namespace task4_streaming_v3;last_error.clear();
 if(!m||!n||!splits||(chunk!=2048&&chunk!=4096)){last_error="invalid shape";return -1;}
 if(chunk==2048)score_top512<2048><<<dim3(m,splits),THREADS,0,(cudaStream_t)stream>>>((uint8_t*)q,(uint8_t*)kv,(float*)scales,(float*)weights,(uint32_t*)starts,(uint32_t*)ends,(float*)vals,(int*)ids,m,n,splits,max_width,nullptr,(int*)status);
 else score_top512<4096><<<dim3(m,splits),THREADS,0,(cudaStream_t)stream>>>((uint8_t*)q,(uint8_t*)kv,(float*)scales,(float*)weights,(uint32_t*)starts,(uint32_t*)ends,(float*)vals,(int*)ids,m,n,splits,max_width,nullptr,(int*)status);
 auto e=cudaGetLastError();if(e!=cudaSuccess)last_error=cudaGetErrorString(e);return int(e);
}
extern "C" int task4_streaming_v3_debug(void*q,void*kv,void*scales,void*weights,void*starts,void*ends,void*vals,void*ids,void*status,void*debug,
 uint32_t m,uint32_t n,uint32_t splits,uint32_t chunk,uint32_t max_width,uint64_t stream){
 using namespace task4_streaming_v3;
 if(chunk==2048)score_top512<2048><<<dim3(m,splits),THREADS,0,(cudaStream_t)stream>>>((uint8_t*)q,(uint8_t*)kv,(float*)scales,(float*)weights,(uint32_t*)starts,(uint32_t*)ends,(float*)vals,(int*)ids,m,n,splits,max_width,(float*)debug,(int*)status);
 else if(chunk==4096)score_top512<4096><<<dim3(m,splits),THREADS,0,(cudaStream_t)stream>>>((uint8_t*)q,(uint8_t*)kv,(float*)scales,(float*)weights,(uint32_t*)starts,(uint32_t*)ends,(float*)vals,(int*)ids,m,n,splits,max_width,(float*)debug,(int*)status);
 else return -1;auto e=cudaGetLastError();if(e!=cudaSuccess)last_error=cudaGetErrorString(e);return int(e);
}
extern "C" int task4_streaming_v3_merge(void*vals,void*ids,void*starts,void*ends,void*out,void*status,uint32_t m,uint32_t n,uint32_t splits,uint64_t stream){
 task4_streaming_v3::merge512<<<m,256,0,(cudaStream_t)stream>>>((float*)vals,(int*)ids,(uint32_t*)starts,(uint32_t*)ends,(int*)out,(int*)status,m,n,splits);
 auto e=cudaGetLastError();if(e!=cudaSuccess)last_error=cudaGetErrorString(e);return int(e);
}
