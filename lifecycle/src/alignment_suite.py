from run_suite import attempt,run,root
import time
for rep in range(3):
    for mode in (("native","resident") if rep%2==0 else ("resident","native")):
        label=f"alignment-{mode}-r{rep}-obs0"
        attempt(label,run,label,rep,False,mode,8,[],False,False,(),False,True)
label="alignment-native-r0-obs1"
attempt(label,run,label,0,True,"native",8,[],False,False,(),False,True)
(root/"private/alignment-finished").write_text(str(time.time())+"\n")
