"""Generate deterministic q4e serve transcripts for comparison across draft modes.

Run once without drafts and once with --spec 2 --lookup 7. Compare stdout
byte for byte. Diagnostics and acceptance counters go to stderr.
"""
import json
import subprocess
import sys


def receive(proc, marker):
    tokens = []
    for line in proc.stdout:
        if line.startswith("ERR"):
            raise RuntimeError(line)
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith(marker):
            print(line.strip(), file=sys.stderr)
            if marker == "DONE" and (len(tokens) != int(line.split()[1]) or not tokens):
                raise RuntimeError("incomplete generation")
            return tokens
    raise RuntimeError("engine exited before " + marker)


def generate(proc, ids, sample=False):
    params = "temperature=0.6 top_k=12 seed=73 " if sample else ""
    print("GEN 48 " + params + ",".join(map(str, ids)), file=proc.stdin, flush=True)
    tokens = receive(proc, "DONE")
    print(json.dumps(tokens), flush=True)
    return tokens


def main():
    binary, model, *args = sys.argv[1:]
    command = [binary, "--serve", "--native", model, "--max-context", "8192", *args]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            receive(proc, "READY")
            short = [1, 42, 123, 456]
            for sample in (False, True):
                generate(proc, short, sample)
                prompt = [4, 9, 81, 23, 7, 31, 202, 144] * 258 + [4]
                answer = generate(proc, prompt, sample)
                generate(proc, prompt + answer + [94, 72, 198], sample)
                generate(proc, short, sample)
            print("QUIT", file=proc.stdin, flush=True)
            if proc.wait(timeout=30):
                raise RuntimeError("engine failed at shutdown")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    main()
