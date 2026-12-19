#!/usr/bin/env bash
# GPU 컨테이너에서 llama-server 를 띄운다.
#
# GPU가 할당된 컨테이너 안에서 실행한다.
# 다른 컨테이너와 네트워크를 공유하면(--network container:<이름>)
# 그 컨테이너에서도 127.0.0.1:$PORT 로 서버에 접속할 수 있다.
#
# 사용:
#   bash scripts/gpu_serve.sh <gguf 경로> [포트] [llama-server 경로]
#
# 예:
#   bash scripts/gpu_serve.sh /path/to/Qwen3-8B-Q4_K_M.gguf 8080
set -euo pipefail

# docker exec -d 로 띄우면 표준출력이 버려지므로, 준비 과정도 파일에 남긴다.
mkdir -p /workspace/logs
exec > >(tee -a /workspace/logs/gpu_serve.log) 2>&1
echo "===== $(date '+%F %T') gpu_serve 시작 ====="

GGUF="${1:?사용법: gpu_serve.sh <gguf> [port] [llama-server]}"
PORT="${2:-8080}"

# 같은 포트에서 서버가 응답하면 중복 실행하지 않는다.
if curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok; then
  echo "이미 서버가 떠 있다 → http://127.0.0.1:$PORT (아무것도 하지 않음)"
  exit 0
fi

# 3번째 인자가 숫자면 컨텍스트 크기로 받는다.
LS="${3:-}"
if [[ "$LS" =~ ^[0-9]+$ ]]; then
  CTX="$LS"
  LS=""
fi

# 실행 가능한지(--version 이 실제로 도는지)까지 확인한다.
# 공유 마운트에 있는 빌드는 실행 환경에 따라 libgomp 같은 라이브러리가 없어 실행되지 않을 수 있다.
if [ -z "$LS" ]; then
  for cand in \
    /home/dev/llama.cpp/build/bin/llama-server \
    /workspace/tools/llama-cuda/llama-server \
    /workspace/tools/llama.cpp/build/bin/llama-server \
    /workspace/tools/llama-b10360/llama-server
  do
    if [ -x "$cand" ] && "$cand" --version >/dev/null 2>&1; then
      LS="$cand"; break
    fi
    [ -x "$cand" ] && echo "건너뜀(실행 불가): $cand"
  done
fi
[ -n "$LS" ] || { echo "실행 가능한 llama-server 를 찾지 못했다"; exit 1; }

# CUDA 라이브러리로 GPU 빌드 여부를 확인한다.
# 주의: llama-server --version 은 백엔드를 출력하지 않는다. 링크된 라이브러리와
# 바이너리 옆 ggml 백엔드 .so 로 판별해야 한다.
BINDIR="$(dirname "$LS")"
if ls "$BINDIR"/libggml-cuda.so* >/dev/null 2>&1 \
   || ldd "$LS" 2>/dev/null | grep -qiE 'libcud(art|a)|libcublas'; then
  echo "CUDA 빌드 확인: $LS"
elif [ -n "${ALLOW_CPU:-}" ]; then
  echo "CPU 빌드로 강행: $LS"
else
  echo "경고: CUDA 빌드로 보이지 않는다 ($LS)"
  echo "      CPU 로 강행하려면 ALLOW_CPU=1 을 붙여 다시 실행하라"
  exit 2
fi

mkdir -p /workspace/logs
LOG="/workspace/logs/server_${PORT}_$(basename "$GGUF" .gguf).log"
# 실행 환경마다 uid 가 달라 기존 로그 파일에 쓸 수 없는 경우가 있다.
# 기본 로그 경로에 쓸 수 없으면 /tmp 를 사용한다.
if ! : > "$LOG" 2>/dev/null; then
  echo "로그 경로에 쓸 수 없어 대체 경로 사용: $LOG"
  LOG="/tmp/server_${PORT}.log"
  : > "$LOG" || { echo "대체 로그도 쓸 수 없다"; exit 1; }
fi

echo "서버: $LS"
echo "모델: $GGUF"
echo "로그: $LOG"

# -c 32768 / -np 4 = 슬롯당 8192 토큰.
# 인간 원문 전체를 포함하는 재작성 프롬프트에 맞춰 슬롯당 컨텍스트를 확보한다.
# 컨텍스트는 4번째 인자 또는 CTX 환경변수로 조정 (두 모델을 동시에 띄울 때 줄인다)
CTX="${4:-${CTX:-32768}}"
echo "컨텍스트: $CTX (슬롯 4개 → 슬롯당 $((CTX/4)))"
"$LS" -m "$GGUF" -ngl 99 -c "$CTX" -np 4 \
      --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
SRV=$!
echo "pid=$SRV, 헬스체크 대기..."

for _ in $(seq 1 240); do
  if curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q ok; then
    echo "준비 완료 → http://127.0.0.1:$PORT"
    exit 0
  fi
  sleep 5
done

echo "20분 내 준비되지 않음. 로그 확인: $LOG"
exit 1
