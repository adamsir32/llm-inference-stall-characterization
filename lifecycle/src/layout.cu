// Keep page permutation and logical KV bytes identical while changing physical layout.
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#define CK(x) do { auto e=(x); if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while(0)
using Clock=std::chrono::steady_clock;
double us(Clock::time_point start){return std::chrono::duration<double,std::micro>(Clock::now()-start).count();}
int main(int argc,char**argv){
    int rep=argc>1?std::atoi(argv[1]):0;
    constexpr size_t layer_bytes=65536,layers=32,page_bytes=layers*layer_bytes;
    constexpr size_t cap=size_t(1)<<30;
    unsigned char *host,*dev;
    CK(cudaMallocHost(&host,cap));CK(cudaMalloc(&dev,cap));
    std::vector<unsigned char> ref(cap),check(cap);
    cudaStream_t stream;cudaEvent_t a,b;CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));
    std::puts("rep,MiB,layer_major,d2h,batch,trial,entries,host_calls,list_us,submit_us,wall_us,event_ms,verified");
    for(size_t pages:{size_t(64),size_t(512)}){
        size_t total=pages*page_bytes;
        std::vector<int> order(pages);std::iota(order.begin(),order.end(),0);
        std::mt19937 rng(4000+rep);std::shuffle(order.begin(),order.end(),rng);
        for(int layout:{0,1}){
            auto pos=[&](size_t p,size_t l){return layer_bytes*(layout?l*pages+p:p*layers+l);};
            for(size_t p=0;p<pages;++p)for(size_t l=0;l<layers;++l){
                auto ptr=reinterpret_cast<uint32_t*>(ref.data()+pos(p,l));
                for(size_t w=0;w<layer_bytes/4;++w)ptr[w]=uint32_t((p*layers+l)*16411+w)*2654435761U;
            }
            for(int d2h:{0,1})for(int batch:{0,1})for(int trial=-1;trial<3;++trial){
                if(d2h){CK(cudaMemcpy(dev,ref.data(),total,cudaMemcpyHostToDevice));std::memset(host,0,total);}
                else{std::memcpy(host,ref.data(),total);CK(cudaMemset(dev,0,total));}
                CK(cudaDeviceSynchronize());
                size_t entries=pages*(layout?layers:1);
                std::vector<CUdeviceptr> src(entries),dst(entries);std::vector<size_t> sizes(entries);
                auto t=Clock::now();size_t i=0;
                for(size_t l=0;l<(layout?layers:1);++l)for(size_t p=0;p<pages;++p){
                    src[i]=(CUdeviceptr)(d2h?dev:host)+pos(p,l);
                    dst[i]=(CUdeviceptr)(d2h?host:dev)+pos(order[p],l);sizes[i++]=layout?layer_bytes:page_bytes;
                }
                double list=us(t);t=Clock::now();CK(cudaEventRecord(a,stream));
                if(batch){
                    CUmemcpyAttributes attr{};attr.srcAccessOrder=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
                    size_t index=0,failed=0;
                    if(cuMemcpyBatchAsync(dst.data(),src.data(),sizes.data(),entries,&attr,&index,1,&failed,stream)!=CUDA_SUCCESS)
                        throw std::runtime_error("cuMemcpyBatchAsync failed");
                }else for(size_t j=0;j<entries;++j)
                    CK(cudaMemcpyAsync((void*)dst[j],(void*)src[j],sizes[j],d2h?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice,stream));
                double sub=us(t);CK(cudaEventRecord(b,stream));CK(cudaEventSynchronize(b));
                double wall=us(t);float ms;CK(cudaEventElapsedTime(&ms,a,b));
                if(!d2h)CK(cudaMemcpy(check.data(),dev,total,cudaMemcpyDeviceToHost));
                auto actual=d2h?host:check.data();bool ok=true;
                for(size_t p=0;p<pages&&ok;++p)for(size_t l=0;l<layers;++l)
                    if(std::memcmp(ref.data()+pos(p,l),actual+pos(order[p],l),layer_bytes)){ok=false;break;}
                if(trial>=0)std::printf("%d,%zu,%d,%d,%d,%d,%zu,%zu,%.3f,%.3f,%.3f,%.6f,%d\n",
                    rep,total>>20,layout,d2h,batch,trial,entries,batch?1:entries,list,sub,wall,ms,ok);
                if(!ok)return 3;
            }
        }
    }
    CK(cudaFreeHost(host));CK(cudaFree(dev));CK(cudaStreamDestroy(stream));return 0;
}
