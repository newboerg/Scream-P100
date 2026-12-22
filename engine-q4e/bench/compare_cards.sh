#!/usr/bin/env bash
# Run in a new directory so old dumps cannot mask a failed run.
set -euo pipefail
if [[ $# != 5 || ! $4 =~ ^[2-6]$ ]]; then
    echo "Usage: $0 UPSTREAM FORK FIRST_SHARD.gguf MAX_CARDS NEW_OUTPUT_DIR" >&2
    exit 2
fi
reference=$1 fork=$2 model=$3 max=$4 out=$5
mkdir -- "$out"
python3 - > "$out/prompts.json" <<'PYTHON'
import json
print(json.dumps([[1,42,123,456]] + [
    [1]+[i*7919%100000 for i in range(n)] for n in (256,32,1024,2056,4096)
]))
PYTHON
unset Q4E_LAYER_SPLIT Q4E_PF Q4E_WIN
export Q4E_CTX=8192
run_case() {
    local name=$1
    shift
    "$@" --model "$model" --prompts "$out/prompts.json" --greedy 16 --dump "$out/$name" > "$out/$name.log" 2>&1 || {
        tail -20 "$out/$name.log" >&2
        return 1
    }
    for i in 0 1 2 3 4 5; do
        [[ $(stat -c %s "$out/$name.$i") == 993280 && $(wc -l < "$out/$name.$i.tok") == 16 ]]
        cmp "$out/$baseline.$i" "$out/$name.$i"
        cmp "$out/$baseline.$i.tok" "$out/$name.$i.tok"
    done
    echo "$name passed"
}
baseline=reference
run_case reference "$reference"
run_case default "$fork"
run_case cards-2 "$fork" --cards 2

Q4E_LAYER_SPLIT=1 run_case bulk-2 "$fork" --cards 2
for ((n=3; n<=max; n++)); do
    run_case "bulk-$n" "$fork" --cards "$n"
done

# Check the fallback independently against upstream with the same window size.
export Q4E_PF=0 Q4E_WIN=8
baseline=windows
run_case windows "$reference"
Q4E_LAYER_SPLIT=1 run_case layers-2 "$fork" --cards 2
for ((n=3; n<=max; n++)); do
    run_case "cards-$n" "$fork" --cards "$n"
done
