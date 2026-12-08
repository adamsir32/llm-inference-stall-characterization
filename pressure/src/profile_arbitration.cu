// Profile the unchanged arbitration trial with direct CUDA 13 CUPTI or system Nsight.
#include <dlfcn.h>
#include <sys/stat.h>
#include <nvtx3/nvToolsExt.h>
#include <stdexcept>
#include <string>
#include <algorithm>
static std::string trace_root;
static void (*trace_begin)(const char*)=nullptr;
static void (*trace_finish)()=nullptr;
static void start_profile(const char* label) {
    if(trace_begin){
        std::string sample(label);
        std::replace(sample.begin(),sample.end(),'/','-');
        const std::string path=trace_root+"/cupti-"+sample;
        if(mkdir(path.c_str(),0755))throw std::runtime_error("cannot create capture");
        trace_begin(path.c_str());
    }
    nvtxRangePushA(label);
}
static void end_profile() {
    nvtxRangePop();
    if(trace_finish)trace_finish();
}
#undef nvtxRangePushA
#undef nvtxRangePop
#define nvtxRangePushA(v) start_profile(v)
#define nvtxRangePop() end_profile()
#define main standard_arbitration_main
#include "arbitration.cu"
#undef main

int main(int argc,char** argv) {
    if(argc!=3 && argc!=4)return 2;
    trace_root=argv[2];
    if(argc==4){
        void* lib=dlopen(argv[3],RTLD_NOW|RTLD_LOCAL);
        if(!lib)throw std::runtime_error(dlerror());
        trace_begin=reinterpret_cast<void(*)(const char*)>(dlsym(lib,"begin"));
        trace_finish=reinterpret_cast<void(*)()>(dlsym(lib,"finish"));
        if(!trace_begin || !trace_finish)throw std::runtime_error("collector entry point");
    }
    Buffer bulk(1024*MiB),small(16*MiB);SubmitThread issuer;
    const std::vector<Case> cases={{1024*MiB,2*MiB,64*1024,32,0,1,1,0,35},
        {1024*MiB,2*MiB,64*1024,32,1,1,1,0,35},{1024*MiB,16*MiB,512*1024,32,4,1,1,2,35},
        {1024*MiB,2*MiB,64*1024,32,4,0,1,0,35},{1024*MiB,2*MiB,64*1024,128,4,2,1,0,35}};
    puts("rep,case_id,sample,long_bytes,short_bytes,frag,group,depth,mode,split,dir,phase,calls,anchor_uncert_us,due_us,short_call_us,short_ret_us,short_cpu_us,long_submit_us,producer_cpu_us,api_cpu_us,api_wall_us,wait_cpu_us,long_begin_ms,long_end_ms,short_begin_ms,short_end_ms,full,verified,anchor_ns");
    for(size_t i=0;i<cases.size();i++)for(int sample=0;sample<2;sample++)
        trial(bulk,small,issuer,cases[i],atoi(argv[1]),i,sample,true);
}
