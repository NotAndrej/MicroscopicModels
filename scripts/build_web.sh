#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CC="${CLANG:-clang}"

"$CC" --target=wasm32 -O3 -msimd128 -ffast-math -nostdlib \
  -Wl,--no-entry \
  -Wl,--allow-undefined \
  -Wl,--export-memory \
  -Wl,--initial-memory=8388608 \
  -Wl,-z,stack-size=1048576 \
  -Wl,--export=mm_model_ptr \
  -Wl,--export=mm_model_capacity \
  -Wl,--export=mm_prompt_ptr \
  -Wl,--export=mm_prompt_capacity \
  -Wl,--export=mm_output_ptr \
  -Wl,--export=mm_output_capacity \
  -Wl,--export=mm_error_ptr \
  -Wl,--export=mm_load \
  -Wl,--export=mm_generate \
  -o "$ROOT/web/wasm/microscopicmodels.wasm" \
  "$ROOT/wasm/microscopicmodels.c"
