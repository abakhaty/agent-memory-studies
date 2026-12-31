#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
fetch() {
  if ! test -f "$2"; then
    curl -fLsS --retry 3 "$1" -o "$2.part"
    echo "$3  $2.part" | sha256sum -c -
    mv "$2.part" "$2"
  fi
  echo "$3  $2" | sha256sum -c -
}
fetch "$(cat url)" bolt.gguf 10b0b549d8ba03e5fef6d1fec5d9d5f5c59ed7aaa880eceefd6d973c92fff99c &
bp=$!
fetch 'https://github.com/ggml-org/llama.cpp/releases/download/b13705/llama-b13705-bin-ubuntu-x64.tar.gz' ll.tgz 64bcfdbe8ceec635bfec489b96963fa1e06d05a88ef6eb2a94a60ce2348a051b
fetch 'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13705' src.tgz 387f8661f31ff23776d4244fa0c343ede6b82619155e273a129e6973584d28fc
tar xzf ll.tgz
tar xzf src.tgz
bash build.sh
wait "$bp"
