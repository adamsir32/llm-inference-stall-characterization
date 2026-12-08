// Independent rate probe. A host callback gates a separate stream. No CUDA calls inside the callback.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
using Clock=std::chrono::steady_clock;
#define CHECK(call) do {cudaError_t e=(call);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}while(0)
struct Gate{std::atomic<bool> release{false};std::atomic<bool> timeout{false};};
void CUDART_CB pause_copy(void *p){
    auto& g=*static_cast<Gate*>(p);
    auto until=Clock::now()+std::chrono::milliseconds(300);
    while(!g.release.load(std::memory_order_acquire)){
        if(Clock::now()>until){g.timeout=true;break;}
        std::this_thread::yield();
    }
}
int main(int argc,char**argv){
    const int rep=argc>1?atoi(argv[1]):0;
    const size_t total=32u<<20;
    unsigned char *host,*device;CHECK(cudaMallocHost(&host,total));CHECK(cudaMalloc(&device,total));
    std::mt19937 rnd(8137+rep);for(size_t i=0;i<total;i++)host[i]=rnd();
    cudaStream_t barrier,stream;CHECK(cudaStreamCreateWithFlags(&barrier,cudaStreamNonBlocking));CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaEvent_t ready,a,b;CHECK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&b));
    puts("rep,kib,depth_cap,submitted,trial,submit_us,device_ms,gate_timeout,verified");
    for(int k=4;k<=4096;k*=2)for(int depth:{32,256,1024})for(int trial=0;trial<4;trial++){
        size_t frag=k*1024,n=std::min<size_t>(depth,total/frag);
        std::vector<size_t> dest(n);std::iota(dest.begin(),dest.end(),0);std::shuffle(dest.begin(),dest.end(),rnd);
        CHECK(cudaMemset(device,0,total));CHECK(cudaDeviceSynchronize());
        Gate gate;CHECK(cudaLaunchHostFunc(barrier,pause_copy,&gate));CHECK(cudaEventRecord(ready,barrier));
        CHECK(cudaStreamWaitEvent(stream,ready));CHECK(cudaEventRecord(a,stream));
        auto start=Clock::now();
        for(size_t i=0;i<n;i++)CHECK(cudaMemcpyAsync(device+dest[i]*frag,host+i*frag,frag,cudaMemcpyHostToDevice,stream));
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        CHECK(cudaEventRecord(b,stream));gate.release.store(true,std::memory_order_release);
        CHECK(cudaEventSynchronize(b));
        float ms;CHECK(cudaEventElapsedTime(&ms,a,b));
        std::vector<unsigned char> back(n*frag);CHECK(cudaMemcpy(back.data(),device,back.size(),cudaMemcpyDeviceToHost));
        bool correct=true;for(size_t i=0;i<n;i++)if(memcmp(host+i*frag,&back[dest[i]*frag],frag)){correct=false;break;}
        printf("%d,%d,%d,%zu,%d,%.4f,%.6f,%d,%d\n",rep,k,depth,n,trial,us,ms,int(gate.timeout.load()),int(correct));fflush(stdout);
        if(!correct)return 9;
    }
}
