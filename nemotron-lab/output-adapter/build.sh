#!/bin/bash
set -eu
g++ -O3 -fopenmp -ffast-math -Wno-deprecated-declarations -std=c++17 -shared -fPIC bolt.cpp -Illama.cpp-b13705/include -Illama.cpp-b13705/ggml/include -Lllama-b13705 -Wl,-rpath,'$ORIGIN/llama-b13705' -lllama -lggml -lggml-base -o new.so && mv new.so bolt.so
