#include <cuda_runtime.h>
#include <cstdint>
__global__ void copy_words(uint4* out,const uint4* in,size_t n){
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)out[i]=in[i];
}
extern "C" int transfer(void* gpu,void* host,size_t bytes,size_t fragment,int d2h,int blocks,cudaStream_t stream){
    if(blocks){
        void* mapped=nullptr;
        cudaError_t e=cudaHostGetDevicePointer(&mapped,host,0);
        if(e!=cudaSuccess)return e;
        copy_words<<<blocks,256,0,stream>>>((uint4*)(d2h?mapped:gpu),(const uint4*)(d2h?gpu:mapped),bytes/16);
        return cudaGetLastError();
    }
    for(size_t off=0;off<bytes;off+=fragment){
        size_t n=bytes-off<fragment?bytes-off:fragment;
        cudaError_t e=cudaMemcpyAsync((char*)(d2h?host:gpu)+off,(char*)(d2h?gpu:host)+off,n,
                                      d2h?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice,stream);
        if(e!=cudaSuccess)return e;
    }
    return 0;
}
