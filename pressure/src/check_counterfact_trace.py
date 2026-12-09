"""CPU checks for device-stream attribution using an independently timed post-workload marker."""
from counterfact_trace import device_order,match_part,stream_identity


def api(corr,start,end):
    return dict(kind="driver",name="cuMemcpyBatchAsync",corr=corr,start=start,end=end)


def copy(corr,stream,n,start,end):
    return dict(kind="copy",name="1",corr=corr,stream=stream,bytes=n,start=start,end=end)


if __name__=="__main__":
    events=[api(1,20,24),copy(1,7,4096,30,34),api(2,22,27),copy(2,9,4096,38,42),
            api(8,200,209),copy(8,7,3217,218,225)]
    marker=dict(start=295,end=315,bytes=3217,ok=True)
    stream=stream_identity(marker,events,100,102)
    assert stream==7
    submit=dict(start=116,end=135,bytes=4096)
    copies,ids,valid=match_part(submit,events,100,102,stream)
    assert valid and ids=={1} and len(copies)==1
    assert not match_part(dict(submit,bytes=8192),events,100,102,stream)[2]
    assert not match_part(dict(submit,start=121),events,100,102,stream)[2]
    assert stream_identity(marker,events+[copy(10,7,3217,250,256)],100,102) is None
    assert stream_identity(dict(marker,start=320),events,100,102) is None
    batch=dict(api(20,100,105),thread=3)
    marker_api=dict(api(21,130,135),kind="runtime",name="cudaMemcpyAsync_v3020",thread=3)
    payload=copy(20,7,8192,105,125)
    signature=[batch,payload,marker_api,copy(21,7,3217,150,155)]
    assert device_order(marker,signature,[8192])==[payload]
    assert device_order(marker,signature+[copy(40,7,128,127,128)],[8192]) is None
    assert device_order(marker,[dict(batch,thread=4),*signature[1:]],[8192]) is None
    assert device_order(marker,[dict(batch,name="cuMemcpyAsync"),*signature[1:]],[8192]) is None
    assert device_order(marker,signature+[copy(20,9,64,110,115)],[8192]) is None
    print("private stream marker, correlated bytes and clock uncertainty checks passed")
