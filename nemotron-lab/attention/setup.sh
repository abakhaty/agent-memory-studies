#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
 echo "This installer targets x86-64 Linux. On Windows use x86-64 WSL2 Ubuntu." >&2
 exit 1
fi
check(){ echo "$1  $2" | sha256sum -c -; }
fetch(){
 if ! test -f "$2"; then
  curl -fL --retry 3 "$1" -o "$2.part"
  check "$3" "$2.part"
  mv "$2.part" "$2"
 fi
 check "$3" "$2"
}
python3 -m venv .venv
.venv/bin/python -m pip install 'numpy==2.3.5' 'scipy==1.17.0'
fetch 'https://github.com/ggml-org/llama.cpp/releases/download/b13705/llama-b13705-bin-ubuntu-x64.tar.gz' ll.tgz 64bcfdbe8ceec635bfec489b96963fa1e06d05a88ef6eb2a94a60ce2348a051b
fetch 'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13705' src.tgz 387f8661f31ff23776d4244fa0c343ede6b82619155e273a129e6973584d28fc
tar xzf ll.tgz
tar xzf src.tgz
bash build.sh
fetch "$(cat url)" bolt.gguf 10b0b549d8ba03e5fef6d1fec5d9d5f5c59ed7aaa880eceefd6d973c92fff99c
echo 'Ready for local inference with .venv/bin/python chat.py'
