#!/usr/bin/env bash
# Deploy Qwen4-35B-A3B with llama.cpp on RTX 3060 Laptop 12 GB + 62 GB RAM.
# Usage: ./deploy-qwen4.sh [build|download|start|check|all] [extra llama-server args]

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_DIR/build}"
MODEL_DIR="${MODEL_DIR:-/workspace/models/Qwen4-35B-A3B-GGUF}"
QUANT="${QUANT:-Q4_K_M}"              # Q2_K | Q4_K_M | Q8_0
SOURCE="${SOURCE:-hf}"                # hf | hf-mirror | modelscope
PROXY="${PROXY:-http://127.0.0.1:7897}" # set to "none" to disable
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
MODEL_ALIAS="${MODEL_ALIAS:-Qwen4-35B-A3B}" # OpenAI API model id
API_KEY="${API_KEY:-}"                       # optional, enables --api-key
CTX_SIZE="${CTX_SIZE:-32768}"           # per-slot context size
KV_CACHE_TYPE="${KV_CACHE_TYPE:-}"      # optional, e.g. q8_0 (enables -ctk/-ctv)
NP="${NP:-1}"                           # parallel slots (1 maximizes single-request context)
CPU_MOE_LAYERS="${CPU_MOE_LAYERS:-all}" # all | N | none
USE_MTP="${USE_MTP:-1}"
USE_VISION="${USE_VISION:-1}"
SLOT_SAVE_DIR="${SLOT_SAVE_DIR:-$MODEL_DIR/.slots}" # enables POST "/slots/0?action=erase"
JOBS="${JOBS:-$(nproc)}"
LLAMA_SERVER="$BUILD_DIR/bin/llama-server"

HF_REPO="ggml-org/Qwen4-35B-A3B-GGUF"
SHARDS=(
    "Qwen4-35B-A3B-${QUANT}-00001-of-00003.gguf"
    "Qwen4-35B-A3B-${QUANT}-00002-of-00003.gguf"
    "Qwen4-35B-A3B-${QUANT}-00003-of-00003.gguf"
)
MMPROJ="mmproj-Qwen4-35B-A3B-Q8_0.gguf"
MTP_SIDECAR="mtp-Qwen4-35B-A3B-Q4_0.gguf"

log() { printf '[deploy-qwen4] %s\n' "$*"; }
die() { printf '[deploy-qwen4] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: ./deploy-qwen4.sh <command> [extra llama-server args]

Commands:
  build     Configure and build llama-server with CUDA
  download  Download Qwen4-35B-A3B GGUF shards (resumable)
  start     Launch llama-server tuned for 12 GB VRAM + 62 GB RAM
  check     Show hardware, build version and model file status
  all       build + download + start

Environment variables:
  QUANT           Q2_K (27.9 GB) | Q4_K_M (32.9 GB, default) | Q8_0 (49 GB)
  SOURCE          hf (default) | hf-mirror | modelscope
  PROXY           http://127.0.0.1:7897 (default) | none
  MODEL_DIR       model download path (default: /workspace/models/Qwen4-35B-A3B-GGUF)
  BUILD_DIR       build path (default: ./build)
  CTX_SIZE        per-slot context size (default: 32768)
  KV_CACHE_TYPE   optional KV cache quantization, e.g. q8_0 (-ctk/-ctv)
  NP              parallel slots (default: 1)
  CPU_MOE_LAYERS  all (default) | N (first N layers on CPU) | none
  USE_MTP         1 (default) | 0
  USE_VISION      1 (default, downloads mmproj) | 0
  SLOT_SAVE_DIR   enables slot cache erase API (default: $MODEL_DIR/.slots)
  HOST, PORT      default 127.0.0.1:8080
  MODEL_ALIAS     OpenAI model id (default: Qwen4-35B-A3B)
  API_KEY         optional API key for --api-key
  JOBS            parallel build jobs (default: nproc)
EOF
}

base_url() {
    case "$SOURCE" in
        modelscope) echo "https://www.modelscope.cn/models/${HF_REPO}/resolve/master" ;;
        hf-mirror)  echo "https://hf-mirror.com/${HF_REPO}/resolve/main" ;;
        hf)         echo "https://huggingface.co/${HF_REPO}/resolve/main" ;;
        *)          die "unknown SOURCE: $SOURCE" ;;
    esac
}

check_version() {
    local tag
    tag="$(git -C "$REPO_DIR" describe --tags --abbrev=0 2>/dev/null || true)"
    log "llama.cpp tag: ${tag:-unknown} (Qwen4 requires >= b12969)"
    if [[ -n "$tag" && "$tag" =~ ^b([0-9]+)$ ]]; then
        (( BASH_REMATCH[1] >= 12969 )) || die "llama.cpp is too old; run: git -C $REPO_DIR pull"
    fi
}

cmd_check() {
    check_version
    log "CPU: $(LC_ALL=C lscpu | awk -F: '/^Model name/ {gsub(/^ +/, "", $2); print $2}') ($(nproc) threads)"
    LC_ALL=C free -h | awk '/^Mem:/ {print "[deploy-qwen4] RAM:", $2, "total,", $7, "available"}'
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader |
            awk '{print "[deploy-qwen4] GPU:", $0}'
    else
        log "GPU: not found"
    fi
    df -h "$( [[ -d "$MODEL_DIR" ]] && echo "$MODEL_DIR" || echo /workspace )" |
        tail -1 | awk '{print "[deploy-qwen4] disk:", $2, "total,", $4, "free"}'
    if [[ -x "$LLAMA_SERVER" ]]; then
        "$LLAMA_SERVER" --version
    else
        log "llama-server not built yet: $LLAMA_SERVER"
    fi
    for f in "${SHARDS[@]}"; do
        if [[ -s "$MODEL_DIR/$f" ]]; then
            log "found: $f ($(du -h "$MODEL_DIR/$f" | cut -f1))"
        else
            log "missing: $f"
        fi
    done
}

cmd_build() {
    check_version
    command -v cmake >/dev/null 2>&1 || die "cmake not found"
    command -v ninja >/dev/null 2>&1 || die "ninja not found"
    command -v nvcc  >/dev/null 2>&1 || die "nvcc not found (install CUDA toolkit or add it to PATH)"
    log "configuring CUDA build in $BUILD_DIR"
    cmake -S "$REPO_DIR" -B "$BUILD_DIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF
    log "building llama-server with $JOBS jobs"
    cmake --build "$BUILD_DIR" --target llama-server -j "$JOBS"
    "$LLAMA_SERVER" --version
}

expected_size() {
    case "$1" in
        Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf)   echo 10948256 ;;
        Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf)   echo 23459811904 ;;
        Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf)   echo 4393913760 ;;
        Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf) echo 10948032 ;;
        Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf) echo 27989660224 ;;
        Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf) echo 4897230240 ;;
        Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf)   echo 10948032 ;;
        Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf)   echo 42619392576 ;;
        Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf)   echo 6373625248 ;;
        mmproj-Qwen4-35B-A3B-Q8_0.gguf)           echo 614194208 ;;
        mtp-Qwen4-35B-A3B-Q4_0.gguf)              echo 1087188640 ;;
        *) echo 0 ;;
    esac
}

download_one() {
    local name="$1" url="$2" part="$MODEL_DIR/$1.part" dest="$MODEL_DIR/$1"
    local expected
    expected="$(expected_size "$name")"
    if [[ -s "$dest" ]]; then
        if [[ "$expected" == "0" || "$(stat -c %s "$dest")" -eq "$expected" ]]; then
            log "already downloaded: $name"
            return 0
        fi
        log "removing incomplete file: $name"
        rm -f "$dest"
    fi
    if [[ -s "$part" && "$expected" != "0" && "$(stat -c %s "$part")" -ge "$expected" ]]; then
        mv -f "$part" "$dest"
        log "already downloaded: $name"
        return 0
    fi
    log "downloading $name from $SOURCE (resumable)"
    curl -fL --retry 5 --retry-delay 3 -C - -o "$part" "$url" || die "failed to download $name"
    if [[ "$expected" != "0" ]]; then
        [[ "$(stat -c %s "$part")" -eq "$expected" ]] || die "size mismatch for $name"
    fi
    mv -f "$part" "$dest"
}

cmd_download() {
    case "$QUANT" in
        Q2_K|Q4_K_M|Q8_0) ;;
        *) die "unsupported QUANT: $QUANT (use Q2_K, Q4_K_M or Q8_0)" ;;
    esac
    if [[ -n "$PROXY" && "$PROXY" != "none" ]]; then
        export http_proxy="$PROXY" https_proxy="$PROXY" HTTP_PROXY="$PROXY" HTTPS_PROXY="$PROXY"
        export NO_PROXY="localhost,127.0.0.1" no_proxy="localhost,127.0.0.1"
        log "using proxy: $PROXY"
    fi
    mkdir -p "$MODEL_DIR"
    local url
    url="$(base_url)"
    for f in "${SHARDS[@]}"; do
        download_one "$f" "$url/$f"
    done
    if [[ "$USE_VISION" == "1" ]]; then
        download_one "$MMPROJ" "$url/$MMPROJ"
    fi
    if [[ "$USE_MTP" == "1" ]]; then
        download_one "$MTP_SIDECAR" "$url/$MTP_SIDECAR"
    fi
    log "model files ready in $MODEL_DIR"
}

cmd_start() {
    [[ -x "$LLAMA_SERVER" ]] || die "llama-server not built; run: $0 build"
    local first_shard="$MODEL_DIR/${SHARDS[0]}"
    [[ -s "$first_shard" ]] || die "model not found: $first_shard (run: $0 download)"

    local args=(
        -m "$first_shard"
        -c "$CTX_SIZE"
        -np "$NP"
        -ngl 99
        -lm mmap
        -lzm on
        -ot per_layer_token_embd=CPU
        --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
        --host "$HOST" --port "$PORT"
    )

    if [[ -n "$KV_CACHE_TYPE" ]]; then
        args+=(-ctk "$KV_CACHE_TYPE" -ctv "$KV_CACHE_TYPE")
    fi
    if [[ -n "$MODEL_ALIAS" ]]; then
        args+=(-a "$MODEL_ALIAS")
    fi
    if [[ -n "$API_KEY" ]]; then
        args+=(--api-key "$API_KEY")
    fi

    if [[ "$CPU_MOE_LAYERS" == "all" ]]; then
        args+=(--cpu-moe)
    elif [[ "$CPU_MOE_LAYERS" =~ ^[0-9]+$ ]]; then
        args+=(-ncmoe "$CPU_MOE_LAYERS")
    elif [[ "$CPU_MOE_LAYERS" != "none" ]]; then
        die "invalid CPU_MOE_LAYERS: $CPU_MOE_LAYERS"
    fi

    if [[ "$USE_MTP" == "1" ]]; then
        args+=(--spec-type draft-mtp --spec-draft-n-max 2)
        if [[ -s "$MODEL_DIR/$MTP_SIDECAR" ]]; then
            args+=(-md "$MODEL_DIR/$MTP_SIDECAR")
        fi
    fi

    if [[ "$USE_VISION" == "1" && -s "$MODEL_DIR/$MMPROJ" ]]; then
        args+=(-mm "$MODEL_DIR/$MMPROJ")
    fi

    if [[ -n "$SLOT_SAVE_DIR" ]]; then
        mkdir -p "$SLOT_SAVE_DIR"
        args+=(--slot-save-path "$SLOT_SAVE_DIR")
    fi

    log "starting llama-server on http://$HOST:$PORT (quant=$QUANT, ctx=$CTX_SIZE, cpu_moe=$CPU_MOE_LAYERS)"
    exec "$LLAMA_SERVER" "${args[@]}" "$@"
}

cmd="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi
case "$cmd" in
    build)    cmd_build "$@" ;;
    download) cmd_download "$@" ;;
    start)    cmd_start "$@" ;;
    check)    cmd_check "$@" ;;
    all)      cmd_build; cmd_download; cmd_start "$@" ;;
    -h|--help|help) usage ;;
    *)        usage; die "unknown command: $cmd" ;;
esac
