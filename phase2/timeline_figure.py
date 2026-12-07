"""Plot an actual B8/1K steady decode timeline on the Nsight time domain."""
from common import *
from graph_analysis import records
from figures import save,colors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

def plot():
    p=R/'granite_native_node_0'
    raw=records(p)
    ranges=read(p/'ranges.csv.gz')
    for r in ranges:r['start']=int(r['start']);r['end']=int(r['end'])
    steps={r['name']:r for r in ranges if r['name'].startswith('P2_step_')}
    start=steps['P2_step_15']['start'];end=steps['P2_step_17']['end']
    tid=steps['P2_step_15']['thread']
    def lane(layout,l,h,y,label,color):
        l=max(start,l);h=min(end,h)
        if h>l:layout[label,color,y].append(((l-start)/1e6,(h-l)/1e6))
    spans=defaultdict(list)
    for r in raw:
        a,b=r['start'],r['end']
        if a>=end or b<=start:continue
        if r['kind']=='kernel':
            if r['node']:lane(spans,a,b,2,'Graph node',colors[0])
            else:lane(spans,a,b,1,'Other kernel',colors[1])
        elif r['kind'] in ('copy','set'):lane(spans,a,b,0,'Copy / set',colors[2])
        elif 'GraphLaunch' in r['name']:lane(spans,a,b,3,'Graph submission','#111111')
    hs=[r for r in ranges if r['thread']==tid and not r['name'].startswith(('P2_','p2_')) and r['start']<end and r['end']>start]
    pts=sorted({start,end,*[max(start,r['start']) for r in hs],*[min(end,r['end']) for r in hs]})
    for a,b in zip(pts,pts[1:]):
        tags=[r for r in hs if r['start']<=a and r['end']>=b]
        s=min(tags,key=lambda r:r['end']-r['start'])['name'] if tags else ''
        if 'get_output' in s:c,label=colors[3],'Await output'
        elif 'prepare_inputs' in s or 'gather_batch' in s:c,label=colors[2],'Input preparation'
        elif 'Scheduler' in s or 'KVCacheManager' in s:c,label=colors[4],'Schedule / KV'
        elif 'sample' in s:c,label=colors[1],'Sampling'
        else:c,label='#a4aab1','Other host work'
        lane(spans,a,b,4,label,c)
    fig,(whole,zoom)=plt.subplots(2,1,figsize=(9.2,4.8),layout='constrained')
    for ax in (whole,zoom):
        for (label,color,y),v in spans.items():ax.broken_barh(v,(y-.30,.60),facecolors=color,edgecolors='none')
        ax.set_yticks([0,1,2,3,4],['GPU copy / set','GPU non-graph','GPU graph nodes','CPU graph launch','CPU thread'])
        ax.set_ylim(-.5,4.7);ax.set_xlabel('Time from start of decode step 15 (ms)')
    whole.set_xlim(0,(end-start)/1e6);whole.set_title('Granite / vLLM · native batch 8 · actual decode steps 15–17',loc='left')
    for step in [16,17]:whole.axvline((steps['P2_step_'+str(step)]['start']-start)/1e6,color='#8c9299',ls=':',lw=1)
    submissions=[(r['start']-start)/1e6 for r in raw if start<r['start']<end and 'GraphLaunch' in r['name']]
    center=submissions[1];zoom.set_xlim(max(0,center-.12),center+.18)
    zoom.set_title('300 µs around the second host graph submission',loc='left')
    handles=[Patch(facecolor=c,label=label) for (label,c,y),_ in spans.items() if y==4]
    whole.legend(handles=handles,ncol=5,fontsize=7,loc='upper left',bbox_to_anchor=(0,1.41))
    save(fig,'aligned_timeline')
if __name__=='__main__':plot()
