#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs checkpoints data/replay

SESSION="tessera-50h"
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session $SESSION already running. Attach with: tmux attach -t $SESSION"
    exit 0
fi

cat > /tmp/run_tessera_50h.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export TORCH_BLAS_PREFER_HIPBLASLT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset OMP_PROC_BIND OMP_PLACES || true

PY_BIN="/opt/venv/bin/python3"
if [ ! -x "$PY_BIN" ]; then
    PY_BIN="python3"
fi

"$PY_BIN" -u train_gpu/train_50h_mi300x.py \
    --hours 50.0 \
    --generations 6 \
    --seed-games 3000 \
    --games-per-gen 80000 \
    --lattice-steps 18 \
    --d-model 2048 \
    --n-layers 32 \
    --n-heads 32 \
    --ffn-dim 5632 \
    --replay-window 3 \
    --bench-games 10 \
    "$@" 2>&1 | tee -a logs/train_50h.log
EOF
chmod +x /tmp/run_tessera_50h.sh

if command -v tmux >/dev/null 2>&1; then
    tmux new-session -d -s "$SESSION" "/tmp/run_tessera_50h.sh $*"
    echo "Launched 50-hour MI300X training in tmux session '$SESSION'."
else
    setsid /tmp/run_tessera_50h.sh "$@" </dev/null >/dev/null 2>&1 &
    echo $! > logs/train_50h.pid
    echo "Launched 50-hour MI300X training via setsid PID $(cat logs/train_50h.pid)."
fi
echo "Monitor logs: tail -f logs/train_50h.log"
