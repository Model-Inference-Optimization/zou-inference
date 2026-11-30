// Task4 standalone same-launch reference/candidate GPU qualification.
// No PyTorch extension, shared venv changes or model service hooks.
#include <cuda_runtime.h>
#include <cuda.h>
#include <cstdint>
#include <string>
#include <deep_gemm/impls/sm120_fp8_mqa_logits.cuh>
#include "sm120_fp8_mqa_logits_kvreuse.cuh"
#include "sm120_fp8_mqa_logits_fragpair.cuh"

namespace {
thread_local std::string last_error;
constexpr int smem_bytes=2*(2*64*128+2*64*4)+3*(128*128+128*4)+2*(2+3)*8;
struct Plan {
  uint32_t m,n,width,stride,splits;
  uint32_t *starts,*ends;
  float *out;
  alignas(64) CUtensorMap q,kv,scales,weights;
};
int map(CUtensorMap &dst,void*ptr,CUtensorMapDataType type,uint64_t x,uint64_t y,
        uint64_t stride,uint32_t bx,uint32_t by,CUtensorMapSwizzle swizzle) {
  uint64_t dims[2]={x,y};uint64_t strides[1]={stride};
  uint32_t boxes[2]={bx,by};uint32_t elem[2]={1,1};
  return int(cuTensorMapEncodeTiled(&dst,type,2,ptr,dims,strides,boxes,elem,
    CU_TENSOR_MAP_INTERLEAVE_NONE,swizzle,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
const void* kernel(int variant) {
  if(variant==0)return reinterpret_cast<void*>(&deep_gemm::sm120_fp8_mqa_logits<64,128,true,2,128,2,3,188,128,256,float>);
  if(variant==1)return reinterpret_cast<void*>(&deep_gemm::task4_sm120_fp8_mqa_logits_kvreuse<64,128,true,2,128,2,3,188,128,256,float>);
  if(variant==2)return reinterpret_cast<void*>(&deep_gemm::task4_sm120_fp8_mqa_logits_fragpair<64,128,true,2,128,2,3,188,128,256,float>);
  return nullptr;
}
}
extern "C" const char* task4_last_error(){return last_error.c_str();}
extern "C" void* task4_prepare(void*q,void*kv,void*scales,void*weights,void*starts,void*ends,void*out,
 uint32_t m,uint32_t n,uint32_t width,uint32_t stride,uint32_t splits) {
  last_error.clear();
  if(!m||!n||!width||stride<width||!splits){last_error="invalid shape/alignment";return nullptr;}
  int device;
  if(cudaGetDevice(&device)!=cudaSuccess){last_error="cudaGetDevice failed";return nullptr;}
  static thread_local bool initialized[32]={};
  if(device<0||device>=32){last_error="invalid device ordinal";return nullptr;}
  if(!initialized[device]){
    cudaDeviceProp prop;
    if(cudaGetDeviceProperties(&prop,device)!=cudaSuccess||prop.major!=12||prop.minor!=0||prop.multiProcessorCount!=188){
      last_error="specialization requires exact SM120/188-SM device";return nullptr;}
    for(int v=0;v<3;++v){
      auto e=cudaFuncSetAttribute(kernel(v),cudaFuncAttributeMaxDynamicSharedMemorySize,smem_bytes);
      if(e!=cudaSuccess){last_error=cudaGetErrorString(e);return nullptr;}
    }
    initialized[device]=true;
  }
  auto p=new Plan{};p->m=m;p->n=n;p->width=width;p->stride=stride;p->splits=splits;
  p->starts=(uint32_t*)starts;p->ends=(uint32_t*)ends;p->out=(float*)out;
  // Scales are one physical row: globalDim[0]=actual n bounds TMA reads.
  // CUDA requires the unused rank-2 row stride to be 16-byte aligned.
  // Round only that stride, with no allocation/padding/copy or visible KV.
  int code;
  if((code=map(p->q,q,CU_TENSOR_MAP_DATA_TYPE_UINT8,128,m*64,128,128,128,CU_TENSOR_MAP_SWIZZLE_128B))||
     (code=map(p->kv,kv,CU_TENSOR_MAP_DATA_TYPE_UINT8,128,n,128,128,128,CU_TENSOR_MAP_SWIZZLE_128B))||
     (code=map(p->scales,scales,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,n,1,((uint64_t(n)+3)/4*4)*4,128,1,CU_TENSOR_MAP_SWIZZLE_NONE))||
     (code=map(p->weights,weights,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,64,m,64*4,64,2,CU_TENSOR_MAP_SWIZZLE_NONE))){
    last_error="cuTensorMapEncodeTiled error "+std::to_string(code);delete p;return nullptr;}
  return p;
}
extern "C" int task4_run(void*handle,int variant,uint64_t stream) {
  auto p=(Plan*)handle;auto k=kernel(variant);
  if(!p||!k){last_error="invalid handle/variant";return -1;}
  void* args[]={&p->m,&p->n,&p->width,&p->stride,&p->starts,&p->ends,&p->out,
                &p->q,&p->kv,&p->scales,&p->weights};
  auto e=cudaLaunchKernel(k,dim3(188,p->splits,1),dim3(384,1,1),args,smem_bytes,(cudaStream_t)stream);
  if(e!=cudaSuccess)last_error=cudaGetErrorString(e);
  return int(e);
}
extern "C" void task4_destroy(void*p){delete (Plan*)p;}

// One host crossing per API call. cudaLaunchKernel copies by-value descriptors
// before returning; Plan does not own or recycle any tensor device storage.
extern "C" int task4_launch(void*q,void*kv,void*scales,void*weights,void*starts,void*ends,void*out,
 uint32_t m,uint32_t n,uint32_t width,uint32_t stride,uint32_t splits,int variant,uint64_t stream) {
  void* p=task4_prepare(q,kv,scales,weights,starts,ends,out,m,n,width,stride,splits);
  if(!p)return -1;
  int e=task4_run(p,variant,stream);task4_destroy(p);return e;
}
