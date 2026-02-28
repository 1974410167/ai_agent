#!/usr/bin/env bash
set -euo pipefail

MODEL="/Users/gehaoyuan/code/models/qwen25-single/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
LLAMA_SERVER="/opt/homebrew/bin/llama-server"
CONDA_BIN="/Users/gehaoyuan/code/miniconda3/bin/conda"
AGENT_SCRIPT="/Users/gehaoyuan/code/ai_agent/first_agent_test/first_agent_test.py"

if [[ ! -x "$LLAMA_SERVER" ]]; then
  echo "llama-server not found: $LLAMA_SERVER"
  exit 1
fi

if [[ ! -f "$MODEL" ]]; then
  echo "model file not found: $MODEL"
  exit 1
fi

if [[ ! -x "$CONDA_BIN" ]]; then
  echo "conda not found: $CONDA_BIN"
  exit 1
fi

# Start local OpenAI-compatible server in background
"$LLAMA_SERVER" \
  -m "$MODEL" \
  --host 127.0.0.1 \
  --port 18080 \
  -ngl 999 \
  -t 8 \
  >/tmp/llama_server_agent.log 2>&1 &
SERVER_PID=$!

cleanup() {
  kill "$SERVER_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# Wait server ready
for i in {1..180}; do
  if curl -s http://127.0.0.1:18080/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

# Wait model ready (avoid 503 Loading model)
for i in {1..120}; do
  READY_RESP="$(curl -s http://127.0.0.1:18080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -H 'Authorization: Bearer local-llm' \
    -d '{"model":"qwen-local","messages":[{"role":"user","content":"你好"}],"stream":false}' || true)"
  if [[ "$READY_RESP" == *"\"choices\""* ]]; then
    break
  fi
  sleep 1
done

echo "llama-server started on 127.0.0.1:18080 and model is ready"

OPENAI_BASE_URL='http://127.0.0.1:18080/v1' \
OPENAI_API_KEY='local-llm' \
MODEL_ID='qwen-local' \
"$CONDA_BIN" run -n ai-agent python "$AGENT_SCRIPT"
