// CUDA 12.8 driver ABI. All streams nonblocking; neither cross-stream CUDA priority nor FIFO is assumed.
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <time.h>

#define CK(x) do {auto err=(x);if(err!=cudaSuccess)throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(err));}while(0)
using Clock=std::chrono::steady_clock;
using Time=Clock::time_point;
constexpr size_t MiB=1ull<<20;
double us(Time start,Time stop){return std::chrono::duration<double,std::micro>(stop-start).count();}
double cpu(){timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec*1e6+t.tv_nsec/1000.;}
struct Event {
    cudaEvent_t e;
    Event(){CK(cudaEventCreate(&e));}
    ~Event(){cudaEventDestroy(e);}
    Event(const Event&)=delete;
    void record(cudaStream_t s){CK(cudaEventRecord(e,s));}
    void wait(){CK(cudaEventSynchronize(e));}
    double ms(const Event& origin)const{float t;CK(cudaEventElapsedTime(&t,origin.e,e));return t;}
};
struct Buffer{
    unsigned char *host,*device;
    size_t size;
    cudaStream_t stream;
    Buffer(size_t n):size(n){CK(cudaMallocHost(&host,n));CK(cudaMalloc(&device,n));CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));}
    void prepare(bool d2h,size_t n,unsigned char val){
        std::memset(host,d2h?0:val,n);CK(cudaMemsetAsync(device,d2h?val:0,n,stream));CK(cudaStreamSynchronize(stream));
    }
    void copy(bool d2h,size_t offset,size_t len){
        CK(cudaMemcpyAsync(d2h?host+offset:device+offset,d2h?device+offset:host+offset,len,
                           d2h?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice,stream));
    }
    bool verify(bool d2h,size_t n,unsigned char val,bool full){
        size_t stride=full?MiB:2*MiB;
        std::vector<unsigned char> buf(MiB),reference(MiB,val);
        for(size_t i=0;i<n;i+=stride){
            size_t width=std::min(n-i,full?MiB:size_t(4));
            const unsigned char *ptr=host+i;
            if(!d2h){CK(cudaMemcpy(buf.data(),device+i,width,cudaMemcpyDeviceToHost));ptr=buf.data();}
            if(std::memcmp(ptr,reference.data(),width)!=0)return false;
        }
        unsigned char last;
        if(!d2h){CK(cudaMemcpy(&last,device+n-1,1,cudaMemcpyDeviceToHost));}
        else last=host[n-1];
        return last==val;
    }
    ~Buffer(){cudaStreamDestroy(stream);cudaFree(device);cudaFreeHost(host);}
};
struct Case {size_t lng,st,frag;int batch,depth,mode,split,dir,phase;};
struct Mark{double call=0,ret=0,cpu=0;};
class SubmitThread{
    std::mutex mutex;std::condition_variable cv;std::function<void()> job;
    bool ready=false,busy=false,stop=false;std::exception_ptr error;
    std::thread thread;
public:
    SubmitThread():thread([this]{
        try{CK(cudaSetDevice(0));CK(cudaFree(nullptr));}catch(...){error=std::current_exception();}
        std::unique_lock<std::mutex> lock(mutex);ready=true;cv.notify_all();
        while(true){
            cv.wait(lock,[&]{return stop||bool(job);});if(stop)return;
            auto task=std::move(job);job={};lock.unlock();
            try{task();}catch(...){error=std::current_exception();}
            lock.lock();busy=false;cv.notify_all();
        }
    }){std::unique_lock<std::mutex> lock(mutex);cv.wait(lock,[&]{return ready;});}
    void submit(std::function<void()> task){std::lock_guard<std::mutex> lock(mutex);busy=true;job=std::move(task);cv.notify_all();}
    void wait(){std::unique_lock<std::mutex> lock(mutex);cv.wait(lock,[&]{return !busy;});if(error)std::rethrow_exception(error);}
    ~SubmitThread(){{std::lock_guard<std::mutex> lock(mutex);stop=true;cv.notify_all();}thread.join();}
};
void trial(Buffer& bulk,Buffer& small,SubmitThread& issuer,const Case& x,int rep,int idx,int sample,bool range){
    bool longout=x.dir==1||x.dir==3, shortout=x.dir==1||x.dir==2;
    const unsigned char value=static_cast<unsigned char>(1+(idx*13+rep*31+sample*11)%247);
    bulk.prepare(longout,x.lng,value);small.prepare(shortout,x.st,value^0x55);
    const size_t n=x.lng/x.frag, group=std::min<size_t>(x.batch,n);
    std::vector<CUdeviceptr> src(n),dst(n);
    std::vector<size_t> sizes(n,x.frag);
    for(size_t i=0;i<n;i++){
        size_t j=i*x.frag;
        src[i]=(CUdeviceptr)(longout?bulk.device+j:bulk.host+j);
        dst[i]=(CUdeviceptr)(longout?bulk.host+j:bulk.device+j);
    }
    std::vector<std::unique_ptr<Event>> marks;for(size_t i=0;i<n;i+=group)marks.emplace_back(new Event);
    std::vector<cudaGraph_t> graphs;std::vector<cudaGraphExec_t> instantiated;
    if(x.mode==2)for(size_t i=0;i<n;i+=group){
        cudaGraph_t graph;cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(bulk.stream,cudaStreamCaptureModeThreadLocal));
        for(size_t j=i;j<std::min(n,i+group);j++)bulk.copy(longout,j*x.frag,x.frag);
        CK(cudaStreamEndCapture(bulk.stream,&graph)); CK(cudaGraphInstantiate(&exec,graph,0));
        graphs.push_back(graph);instantiated.push_back(exec);
    }
    Event zero,lbegin,lend,sbegin,send;
    Time anchor0=Clock::now();zero.record(bulk.stream);zero.wait();Time anchor=Clock::now();
    // The gated short issuer measures both CPU wake-up and submission time.
    const double due=double(x.lng)/50000.*x.phase/100.;
    Time release=anchor+std::chrono::microseconds((long long)due);
    Mark short_host;
    auto short_submit=[&](){
        std::this_thread::sleep_until(release);
        double c=cpu();short_host.call=us(anchor,Clock::now());sbegin.record(small.stream);
        if(x.st)small.copy(shortout,0,x.st);send.record(small.stream);
        short_host.ret=us(anchor,Clock::now());short_host.cpu=cpu()-c;
    };
    bool dispatched=false;
    std::string label="arb/"+std::to_string(idx)+"/"+std::to_string(sample);
    if(range)nvtxRangePushA(label.c_str());
    if(x.split)issuer.submit(short_submit);
    double cpu0=cpu(),api_cpu=0,api_wall=0,wait_cpu=0;
    size_t calls=0;
    lbegin.record(bulk.stream);
    for(size_t i=0,k=0;i<n;i+=group,k++){
        size_t end=std::min(n,i+group);
        if(x.depth&&k>=size_t(x.depth)){double v=cpu();marks[k-x.depth]->wait();wait_cpu+=cpu()-v;}
        if(!x.split&&!dispatched&&Clock::now()>=release){short_submit();dispatched=true;}
        Time started=Clock::now();double pc=cpu();
        if(x.mode==0){
            for(size_t j=i;j<end;j++)bulk.copy(longout,j*x.frag,x.frag);
            calls+=end-i;
        }else if(x.mode==1){
            CUmemcpyAttributes attr{};attr.srcAccessOrder=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
            size_t pos=0,bad=0;
            CUresult rc=cuMemcpyBatchAsync(dst.data()+i,src.data()+i,sizes.data()+i,end-i,&attr,&pos,1,&bad,bulk.stream);
            if(rc!=CUDA_SUCCESS)throw std::runtime_error("cuMemcpyBatchAsync "+std::to_string(rc));
            calls++;
        }else{CK(cudaGraphLaunch(instantiated[k],bulk.stream));calls++;}
        api_cpu+=cpu()-pc;api_wall+=us(started,Clock::now());marks[k]->record(bulk.stream);
    }
    lend.record(bulk.stream);double long_submit=us(anchor,Clock::now()),producer_cpu=cpu()-cpu0;
    if(x.split)issuer.wait();else if(!dispatched)short_submit();
    send.wait();lend.wait();
    if(range)nvtxRangePop();
    bool full=sample==0&&idx%17==0;
    bool ok=(!x.lng||bulk.verify(longout,x.lng,value,full))&&(!x.st||small.verify(shortout,x.st,value^0x55,full));
    printf("%d,%d,%d,%zu,%zu,%zu,%d,%d,%d,%d,%d,%d,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.5f,%.5f,%.5f,%d,%d,%lld\n",
           rep,idx,sample,x.lng,x.st,x.frag,x.batch,x.depth,x.mode,x.split,x.dir,x.phase,calls,us(anchor0,anchor),due,
           short_host.call,short_host.ret,short_host.cpu,long_submit,producer_cpu,api_cpu,api_wall,wait_cpu,
           lbegin.ms(zero),lend.ms(zero),sbegin.ms(zero),send.ms(zero),int(full),int(ok),
           (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(anchor.time_since_epoch()).count());
    fflush(stdout);
    if(!ok)throw std::runtime_error("copy mismatch");
    for(auto a:instantiated)cudaGraphExecDestroy(a);for(auto a:graphs)cudaGraphDestroy(a);
}
int main(int argc,char** argv){
    int rep=argc>1?atoi(argv[1]):0;
    bool profile=argc>2&&std::string(argv[2])=="profile";
    bool tail=argc>2&&std::string(argv[2])=="tail";
    bool host_test=argc>2&&std::string(argv[2])=="host";
    std::vector<Case> cases;
    for(int mode=0;mode<=2;mode++)for(int group:{4,32,128})for(int depth:{0,1,4})if(mode!=2||group==128)
        cases.push_back({1024*MiB,2*MiB,64*1024,group,depth,mode,1,0,35});
    for(int frag:{64,512,2048})for(int split:{0,1})for(int d:{0,1,2,3})
        cases.push_back({1024*MiB,16*MiB,size_t(frag)*1024,32,4,1,split,d,35});
    for(int sz:{1,2,4,8})for(int st:{2,16,128,512})for(int phase:{15,65})
        cases.push_back({size_t(sz)*1024*MiB,size_t(st)*MiB,512*1024,32,4,1,1,0,phase});
    for(int dir:{0,1,2,3})for(int depth:{0,1,4})
        cases.push_back({1024*MiB,4,64*1024,32,depth,1,1,dir,35});
    for(int d:{0,1})for(size_t sz:{size_t(4),2*MiB,16*MiB,128*MiB,512*MiB})
        cases.push_back({0,sz,64*1024,32,4,1,1,d,0});
    for(int dir:{0,1})for(int sz:{1,2,4,8})
        cases.push_back({size_t(sz)*1024*MiB,0,512*1024,32,4,1,1,dir,0});
    if(tail)cases={{1024*MiB,2*MiB,64*1024,32,0,1,1,0,35},{1024*MiB,2*MiB,64*1024,32,1,1,1,0,35},{1024*MiB,2*MiB,64*1024,32,4,1,1,0,35},{0,2*MiB,64*1024,32,4,1,1,0,0}};
    if(host_test){cases.clear();for(int split:{0,1})for(int dir:{0,1,2})cases.push_back({1024*MiB,2*MiB,64*1024,32,4,1,split,dir,35});}
    if(profile)cases={{1024*MiB,2*MiB,64*1024,32,0,1,1,0,35},{1024*MiB,4,64*1024,32,4,1,1,1,35},{1024*MiB,16*MiB,512*1024,32,4,1,1,2,35}};
    std::shuffle(cases.begin(),cases.end(),std::mt19937(180+rep));
    size_t a=0,b=0;for(auto x:cases){a=std::max(a,x.lng);b=std::max(b,x.st);}
    Buffer bulk(a),small(b);SubmitThread issuer;
    puts("rep,case_id,sample,long_bytes,short_bytes,frag,group,depth,mode,split,dir,phase,calls,anchor_uncert_us,due_us,short_call_us,short_ret_us,short_cpu_us,long_submit_us,producer_cpu_us,api_cpu_us,api_wall_us,wait_cpu_us,long_begin_ms,long_end_ms,short_begin_ms,short_end_ms,full,verified,anchor_ns");
    for(size_t i=0;i<cases.size();i++)for(int t=0;t<(profile?2:tail?24:host_test?6:3);t++)trial(bulk,small,issuer,cases[i],rep,i,t,profile);
}
