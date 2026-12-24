set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

llama_dir := justfile_directory() / "vendor/llama.cpp"
llama_build := llama_dir / "build"
llama_bin := llama_build / "bin"
# pinned llama.cpp commit; change it to upgrade
llama_rev := "1ab7e5ad2d4e7295c94c3b966a3e0b70fa365865"

check_flags := "-collection:lib=./lib"
build_flags := check_flags + " -extra-linker-flags:'-L" + llama_bin + " -Wl,-rpath," + llama_bin + "'"
debug_flags := "-debug -sanitize:address"
release_flags := "-o:speed"

build: prepare
    odin build src {{build_flags}} -out:build/fala

build-debug: prepare
    odin build src {{build_flags}} {{debug_flags}} -out:build/fala-debug

build-release: prepare
    odin build src {{build_flags}} {{release_flags}} -out:build/fala-release

# build, then run the binary (example: just run worker 8081)
run *args: build
    ./build/fala {{args}}

debug *args: build-debug
    ./build/fala-debug {{args}}

release *args: build-release
    ./build/fala-release {{args}}

# bench and experiments are not part of the binary; check that they still compile
[parallel]
check: (check-package "src") (check-package "src/bench" "-no-entry-point") (check-package "src/experiments" "-no-entry-point")

[private]
check-package dir *flags:
    odin check {{dir}} {{flags}} {{check_flags}}

format:
    rg --files src lib -g '*.odin' | xargs -n1 odinfmt -w

clean:
    rm -rf build

# Generate ctags for Odin's core and vendor plus this project.
tags:
    odin-tags --output-path tags "$(odin root)/core" "$(odin root)/vendor" src lib

[private]
prepare: llama-build check
    @mkdir -p build

# clone llama.cpp at llama_rev and build it (CUDA when an NVIDIA GPU is present); skip when already built at llama_rev
llama-build:
    #!/usr/bin/env bash
    set -euo pipefail
    stamp="{{llama_build}}/.rev"
    if [[ -f "$stamp" && "$(cat "$stamp")" == "{{llama_rev}}" ]]; then
        exit 0
    fi
    if [[ ! -d "{{llama_dir}}/.git" ]]; then
        git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "{{llama_dir}}"
    fi
    if ! git -C "{{llama_dir}}" cat-file -e "{{llama_rev}}^{commit}" 2>/dev/null; then
        git -C "{{llama_dir}}" fetch origin "{{llama_rev}}"
    fi
    git -C "{{llama_dir}}" checkout --detach "{{llama_rev}}"
    cmake_args=(-DCMAKE_BUILD_TYPE=Release)
    if lspci 2>/dev/null | grep -qi nvidia; then
        cmake_args+=(-DGGML_CUDA=ON)
    fi
    cmake -S "{{llama_dir}}" -B "{{llama_build}}" "${cmake_args[@]}"
    # TODO: run this on Linux, only dry-run on Windows so far: rm vendor/llama.cpp/build/.rev && just test
    # Only what fala links and runs. A bare -j starts every compiler at once with make, which can use up the memory.
    cmake --build "{{llama_build}}" --target llama llama-server -j "$(getconf _NPROCESSORS_ONLN)"
    "{{llama_bin}}/llama-server" --version
    echo "{{llama_rev}}" > "$stamp"

test: llama-build test-packages

[private]
[parallel]
test-packages: (test-package "src" "test") (test-package "src/inference" "test-inference")

[private]
test-package dir out:
    mkdir -p build
    odin test {{dir}} -out:./build/{{out}} -collection:lib=./lib \
        -extra-linker-flags:"-L{{llama_bin}} -Wl,-rpath,{{llama_bin}}"

# start llama-server with a model (default: Qwen3 1.7B Q8_0)
llama model="models/Qwen3-1.7B-Q8_0.gguf":
    {{llama_bin}}/llama-server \
        --model "{{model}}" \
        --ctx-size 4096 \
        --reasoning off \
        --no-cache-prompt \
        -lv 4
