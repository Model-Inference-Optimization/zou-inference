#!/usr/bin/env python3
"""Local protocol and load check, independent of the public benchmark."""
import argparse
import concurrent.futures
import json
import os
import pathlib
import time
import urllib.request

KEY = os.environ["MODEL_API_KEY"]
URL = os.environ.get("MODEL_URL", "http://127.0.0.1:18081/v1/chat/completions")


def one(index, input_words, output_tokens):
    body = {"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": (f"Test {index} hello world ") * input_words}], "stream": True, "stream_options": {"include_usage": True}, "max_tokens": output_tokens, "temperature": 0}
    request = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    chunks = 0
    finish = None
    usage = None
    done = False
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                value = line[6:].strip()
                if value == b"[DONE]":
                    done = True
                    break
                obj = json.loads(value)
                choice = obj["choices"][0]
                if choice["delta"].get("content"):
                    chunks += 1
                    if first is None:
                        first = time.monotonic() - start
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if obj.get("usage"):
                    usage = obj["usage"]
        return {"index": index, "ttft_s": first, "e2e_s": time.monotonic() - start, "chunks": chunks, "finish": finish, "usage": usage, "done": done}
    except Exception as error:
        return {"index": index, "error": repr(error), "elapsed_s": time.monotonic() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--input-words", type=int, default=1024)
    parser.add_argument("--output-tokens", type=int, default=32)
    args = parser.parse_args()
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(one, i, args.input_words, args.output_tokens) for i in range(args.concurrency)]
        for future in concurrent.futures.as_completed(futures):
            print(json.dumps(future.result(), ensure_ascii=False), flush=True)
    print(json.dumps({"total_elapsed_s": time.monotonic() - started}), flush=True)

if __name__ == "__main__":
    main()
