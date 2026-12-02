// Isolated SM120 exact FP8 scoring + local top512. No framework mutation.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <string>
#include <deep_gemm/common/sm120_utils.cuh>
#include <deep_gemm/mma/sm120.cuh>

namespace task4_streaming_v2 {
constexpr int THREADS=256, HEADS=64, DIM=128, TILE=128, TOP=512;
template<int CHUNK> struct Storage {
  using Sort=cub::BlockRadixSort<float,THREADS,CHUNK/THREADS,int>;
  struct Stage {alignas(1024) uint8_t q[HEADS*DIM];uint8_t kv[TILE*DIM];float scales[TILE],weights[HEADS];};
  union {Stage stage;typename Sort::TempStorage sort;};
  float scores[CHUNK];
};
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
 uint32_t m,uint32_t n,uint32_t splits,uint32_t start_base,float*debug,float*discarded,int*exceptions){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=1200
 using namespace deep_gemm;using namespace deep_gemm::mma::sm120;
 __shared__ Storage<CHUNK> st;
 const int row=blockIdx.x, split=blockIdx.y,tid=threadIdx.x;
 const int warp=tid/32,lane=tid%32,g=lane/4,t=lane%4;
 const uint32_t row_start=min(starts[row],n),row_end=min(ends[row],n);
 const uint32_t begin=(row_start/4)*4+uint32_t(split*CHUNK);
 if(tid==0)exceptions[uint64_t(row)*splits+split]=0;
 // All global accesses are bounded. Invisible scores remain -Inf.
 for(int i=tid;i<CHUNK;i+=THREADS)st.scores[i]=-CUDART_INF_F;
 for(int v=tid;v<HEADS*DIM/16;v+=THREADS)
  copy16(st.stage.q+swizzle(v*16),q+uint64_t(row)*HEADS*DIM+v*16);
 if(tid<HEADS)st.stage.weights[tid]=weights[uint64_t(row)*HEADS+tid];
 wait();__syncthreads();
 int input_bad=0;for(int i=tid;i<HEADS*DIM;i+=THREADS)input_bad|=((st.stage.q[i]&127)==127);
 if(tid<HEADS)input_bad|=!isfinite(st.stage.weights[tid]);
 if(input_bad)atomicOr(exceptions+uint64_t(row)*splits+split,2);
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
   int kv_bad=0;for(int i=tid;i<TILE*DIM;i+=THREADS)kv_bad|=((st.stage.kv[i]&127)==127);
   if(tid<TILE)kv_bad|=!isfinite(st.stage.scales[tid]);
   if(kv_bad)atomicOr(exceptions+uint64_t(row)*splits+split,2);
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
    if(key0>=row_start && key0<row_end){st.scores[tile*TILE+warp*16+g]=v0;if(!isfinite(v0))atomicOr(exceptions+uint64_t(row)*splits+split,1);}
    if(key1>=row_start && key1<row_end){st.scores[tile*TILE+warp*16+g+8]=v1;if(!isfinite(v1))atomicOr(exceptions+uint64_t(row)*splits+split,1);}
   }
   __syncthreads();
  }
 }
 if(debug){for(int i=tid;i<CHUNK;i+=THREADS)debug[(uint64_t(row)*splits+split)*CHUNK+i]=st.scores[i];}
 float item[CHUNK/THREADS];int id[CHUNK/THREADS];
 #pragma unroll
 for(int i=0;i<CHUNK/THREADS;++i){
  const int local=tid*(CHUNK/THREADS)+i;const uint32_t key=begin+local;
  item[i]=st.scores[local];id[i]=(key>=row_start && key<row_end)?int(key-row_start):-1;
 }
 __syncthreads();
 typename Storage<CHUNK>::Sort(st.sort).SortDescendingBlockedToStriped(item,id);
 #pragma unroll
 for(int i=0;i<CHUNK/THREADS;++i){
  const int pos=i*THREADS+tid;
  if(pos==TOP)discarded[uint64_t(row)*splits+split]=item[i];
  if(pos<TOP){const uint64_t out=(uint64_t(row)*splits+split)*TOP+pos;values[out]=item[i];indices[out]=id[i];}
 }
#endif
}
__global__ void detect_ambiguity(const float*values,const int*ids,const float*discarded,const int*exceptions,
 const int*selected,const uint32_t*starts,const uint32_t*ends,int*flags,int*out,uint32_t m,uint32_t splits,uint32_t n){
 const int row=blockIdx.x,tid=threadIdx.x;const uint32_t start=min(starts[row],n),end=min(ends[row],n);
 const uint32_t length=end>=start?end-start:0;const uint32_t width=splits*TOP;
 __shared__ float mins[256];__shared__ int greater[256],equal[256],bad[256];
 if(length<=TOP){
  for(int j=tid;j<TOP;j+=blockDim.x)out[uint64_t(row)*TOP+j]=uint32_t(j)<length?j:-1;
  if(tid==0){int b=ends[row]<starts[row]||starts[row]>n||ends[row]>n;for(uint32_t s=0;s<splits;++s)b|=exceptions[uint64_t(row)*splits+s];flags[row]=b;}
  return;
 }
 float threshold=CUDART_INF_F;int exc=ends[row]<starts[row]||starts[row]>n||ends[row]>n;
 for(int j=tid;j<TOP;j+=blockDim.x){int idx=selected[uint64_t(row)*TOP+j];if(idx>=0&&uint32_t(idx)<width)threshold=fminf(threshold,values[uint64_t(row)*width+idx]);else exc=1;}
 mins[tid]=threshold;bad[tid]=exc;__syncthreads();
 for(int delta=128;delta>0;delta>>=1){if(tid<delta){mins[tid]=fminf(mins[tid],mins[tid+delta]);bad[tid]|=bad[tid+delta];}__syncthreads();}
 threshold=mins[0];int gt=0,eq=0;
 for(uint32_t j=tid;j<width;j+=blockDim.x){if(ids[uint64_t(row)*width+j]>=0){float v=values[uint64_t(row)*width+j];gt+=v>threshold;eq+=v==threshold;}}
 for(uint32_t s=tid;s<splits;s+=blockDim.x){exc|=exceptions[uint64_t(row)*splits+s];exc|=discarded[uint64_t(row)*splits+s]>=threshold;}
 greater[tid]=gt;equal[tid]=eq;bad[tid]|=exc;__syncthreads();
 for(int delta=128;delta>0;delta>>=1){if(tid<delta){greater[tid]+=greater[tid+delta];equal[tid]+=equal[tid+delta];bad[tid]|=bad[tid+delta];}__syncthreads();}
 if(tid==0)flags[row]=bad[0]||!isfinite(threshold)||greater[0]+equal[0]>TOP||greater[0]+equal[0]<TOP;
}
__global__ void gather(const int*selected,const int*candidates,int*out,uint32_t m,uint32_t width){
 const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<m*TOP){const uint32_t row=i/TOP;const int idx=selected[i];out[i]=idx>=0&&uint32_t(idx)<width?candidates[uint64_t(row)*width+idx]:-1;}
}
}
namespace {thread_local std::string last_error;}
extern "C" const char* task4_streaming_v2_error(){return last_error.c_str();}
extern "C" int task4_streaming_v2_score(void*q,void*kv,void*scales,void*weights,void*starts,void*ends,void*vals,void*ids,void*discarded,void*exceptions,
 uint32_t m,uint32_t n,uint32_t splits,uint32_t chunk,uint32_t start_base,uint64_t stream){
 using namespace task4_streaming_v2;last_error.clear();
 if(!m||!n||!splits||(chunk!=2048&&chunk!=4096)){last_error="invalid shape";return -1;}
 if(chunk==2048)score_top512<2048><<<dim3(m,splits),THREADS,0,(cudaStream_t)stream>>>((uint8_t*)q,(uint8_t*)kv,(float*)scales,(float*)weights,(uint32_t*)starts,(uint32_t*)ends,(float*)vals,(int*)ids,m,n,splits,start_base,nullptr,(float*)discarded,(int*)exceptions);
 else score_top512<4096><<<dim3(m,splits),THREADS,0,(cudaStream_t)stream>>>((uint8_t*)q,(uint8_t*)kv,(float*)scales,(float*)weights,(uint32_t*)starts,(uint32_t*)ends,(float*)vals,(int*)ids,m,n,splits,start_base,nullptr,(float*)discarded,(int*)exceptions);
 auto e=cudaGetLastError();if(e!=cudaSuccess)last_error=cudaGetErrorString(e);return int(e);
}
extern "C" int task4_streaming_v2_debug(void*q,void*kv,void*scales,void*weights,void*starts,void*ends,void*vals,void*ids,void*debug,void*discarded,void*exceptions,
 uint32_t m,uint32_t n,uint32_t splits,uint32_t chunk,uint64_t stream){
 using namespace task4_streaming_v2;
 if(chunk==2048)score_top512<2048><<<dim3(m,splits),THREADS,0,(cudaStream_t)stream>>>((uint8_t*)q,(uint8_t*)kv,(float*)scales,(float*)weights,(uint32_t*)starts,(uint32_t*)ends,(float*)vals,(int*)ids,m,n,splits,0,(float*)debug,(float*)discarded,(int*)exceptions);
 else if(chunk==4096)score_top512<4096><<<dim3(m,splits),THREADS,0,(cudaStream_t)stream>>>((uint8_t*)q,(uint8_t*)kv,(float*)scales,(float*)weights,(uint32_t*)starts,(uint32_t*)ends,(float*)vals,(int*)ids,m,n,splits,0,(float*)debug,(float*)discarded,(int*)exceptions);
 else return -1;
 auto e=cudaGetLastError();if(e!=cudaSuccess)last_error=cudaGetErrorString(e);return int(e);
}
extern "C" int task4_streaming_v2_gather(void*sel,void*ids,void*out,uint32_t m,uint32_t width,uint64_t stream){
 task4_streaming_v2::gather<<<(m*512+255)/256,256,0,(cudaStream_t)stream>>>((int*)sel,(int*)ids,(int*)out,m,width);
 auto e=cudaGetLastError();if(e!=cudaSuccess)last_error=cudaGetErrorString(e);return int(e);
}

extern "C" int task4_streaming_v2_detect(void*vals,void*ids,void*discarded,void*exceptions,void*selected,void*starts,void*ends,void*flags,void*out,
 uint32_t m,uint32_t splits,uint32_t n,uint64_t stream){
 task4_streaming_v2::detect_ambiguity<<<m,256,0,(cudaStream_t)stream>>>((float*)vals,(int*)ids,(float*)discarded,(int*)exceptions,(int*)selected,(uint32_t*)starts,(uint32_t*)ends,(int*)flags,(int*)out,m,splits,n);
 auto e=cudaGetLastError();if(e!=cudaSuccess)last_error=cudaGetErrorString(e);return int(e);
}
