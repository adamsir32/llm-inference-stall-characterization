"""Select a shape-specific native-kernel setting on blocks 0/1; evaluate block 2 once."""
from common import *
def main():
    z=[r for r in read(T/'causal_pairs.csv') if r['method'] in ('cap','tile32','tile128') and r['rep']=='1'];out=[]
    for (bs,),rs in group(z,['B']).items():
        methods={'native':(1.,1.,1)}
        for (m,),s in group(rs,['method']).items():
            if set(r['block'] for r in s)!=set('012'):continue
            by={r['block']:r for r in s};train=[by[i] for i in '01'];val=by['2']
            if any(r['equal_input']!=r['outputs'] or r['equal_output']!=r['outputs'] for r in train):continue
            methods[m]=((float(train[0]['speed'])*float(train[1]['speed']))**.5,float(val['speed']),int(val['equal_input']==val['outputs']==val['equal_output']))
        choice=max(methods,key=lambda m:methods[m][0])
        tr,ev,eq=methods[choice];out.append(dict(B=bs,selected=choice,train_speed=tr,test_speed=ev,test_equal=eq))
    write('heldout_tiles.csv',out)
if __name__=='__main__':main()
