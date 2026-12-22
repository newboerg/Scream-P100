#!/usr/bin/env bash
# Run in a new directory so old dumps cannot mask a failed run.
set -euo pipefail
if [[ $# != 5 || ! $4 =~ ^[2-6]$ ]]; then
    echo "Usage: $0 UPSTREAM FORK FIRST_SHARD.gguf MAX_CARDS NEW_OUTPUT_DIR" >&2
    exit 2
fi
reference=$1 fork=$2 model=$3 max=$4 out=$5
mkdir -- "$out"
python3 -c 'import json; print(json.dumps([[1,42,123,456],[1]+[i*7919%100000 for i in range(256)]]))' > "$out/prompts.json"
export Q4E_CTX=8192
run_case() {
    local name=$1
    shift
    "$@" --model "$model" --prompts "$out/prompts.json" --greedy 16 --dump "$out/$name" > "$out/$name.log" 2>&1 || {
        tail -20 "$out/$name.log" >&2
        return 1
    }
    for i in 0 1; do
        [[ -s "$out/$name.$i" && $(wc -l < "$out/$name.$i.tok") == 16 ]]
        cmp "$out/reference.$i" "$out/$name.$i"
        cmp "$out/reference.$i.tok" "$out/$name.$i.tok"
    done
    echo "$name passed"
}
run_case reference "$reference"
run_case default "$fork"
for ((n=2; n<=max; n++)); do
    run_case "cards-$n" "$fork" --cards "$n"
done
