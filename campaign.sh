#!/usr/bin/env bash
set -u
: "${PY:?}" "${LLAMA:?}" "${GRANITE:?}"
mkdir -p local/attempts results
run(){
    local fam=$1 mode=$2 b=$3 probe=$4 cases=$5 reps=$6
    local model=$LLAMA
    [[ $fam == granite ]] && model=$GRANITE
    local id=${fam}_${mode}_${b}
    [[ $probe != plain ]] && id=${id}_$probe
    [[ -f results/$id/done.json ]] && return
    local args=("$PY" engine.py --model "$model" --family "$fam" --mode "$mode" --block "$b" --out "results/$id" --probe "$probe" --cases "$cases" --reps "$reps")
    if [[ "$probe" == trace ]]; then
        python3 guard.py "$id" /usr/local/cuda/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --gpu-metrics-devices=0 --gpu-metrics-frequency=10000 --capture-range=cudaProfilerApi --capture-range-end=stop --output="$PWD/local/$id" "${args[@]}" &&
        /usr/local/cuda/bin/nsys export --type sqlite -o "local/$id.sqlite" "local/$id.nsys-rep" > "local/$id.export" 2>&1
    else
        python3 guard.py "$id" "${args[@]}"
    fi
}
main=chat,burst,stagger,long,code,prefix_cold,prefix_hot,json,complex,grammar_control,feedback,agent,repeat
for b in 0 1 2; do
 for f in llama granite; do run "$f" graph "$b" plain "$main" 3; done
done
for b in 0 1 2; do
 run llama eager "$b" plain chat,burst,long,complex,repeat 3
 run llama spec "$b" plain chat,burst,repeat,code 3
done
for f in llama granite; do
 run "$f" graph 0 hooks "$main" 1
 run "$f" graph 0 trace chat,burst,stagger,long,complex,agent,prefix_hot 1
done
run llama spec 0 hooks chat,repeat,code 1
run llama async 0 plain chat,burst,stagger,complex 2
