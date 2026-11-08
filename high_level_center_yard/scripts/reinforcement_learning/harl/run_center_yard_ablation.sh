#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
#
# 连续跑 CenterYard 消融 A0 / A1 / A2 / Full，结果写入独立目录。
#
# 消融矩阵（与论文一致；Hierarchical hold 始终开启）：
#   A0:   hold only
#   A1:   + mid-hold densify + door-band all-hold
#   A2:   + lateral shaping
#   Full: + demo warmup+anneal
#
# 用法示例：
#   ./scripts/reinforcement_learning/harl/run_center_yard_ablation.sh
#   ./scripts/reinforcement_learning/harl/run_center_yard_ablation.sh --variants A0,Full --dry-run
#   ./scripts/reinforcement_learning/harl/run_center_yard_ablation.sh --num-env-steps 1000000 --num-envs 64
#
# 默认公共设置：256 envs，8e7 steps；Full 才开 demo（E_warm=10, E_decay=30）；
# checkpoint 默认开启，每 25 个 HARL 训练轮保存一次。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ISAACLAB_SH="${REPO_ROOT}/isaaclab.sh"
TRAIN_PY="scripts/reinforcement_learning/harl/train.py"

TASK="Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0"
ALGO="mappo"
NUM_ENVS=256
NUM_ENV_STEPS=80000000
SEED=1
OUT_ROOT="${REPO_ROOT}/results/center_yard_ablation"
VARIANTS="A0,A1,A2,Full"
E_WARM=10
E_DECAY=30
SAVE_CHECKPOINTS=1
CHECKPOINT_INTERVAL=25
HEADLESS=1
DRY_RUN=0
KEEP_GOING=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
连续运行 CenterYard 消融实验，每个变体写入独立结果目录。

选项：
  --variants LIST       逗号分隔，默认 A0,A1,A2,Full
  --out-root DIR        结果根目录（默认 results/center_yard_ablation）
  --num-envs N          并行环境数（默认 256）
  --num-env-steps N     每 run 总步数（默认 80000000）
  --seed N              随机种子（默认 1）
  --e-warm N            Full demo warmup episodes（默认 10）
  --e-decay N           Full demo decay episodes（默认 30）
  --checkpoint-interval N  checkpoint 间隔轮数（默认 25）
  --no-save-checkpoints 关闭定期 checkpoint（默认开启）
  --algo NAME           HARL 算法（默认 mappo）
  --task NAME           任务名
  --no-headless         带 GUI 训练
  --keep-going          某一变体失败后继续后续变体
  --dry-run             只打印命令，不真正训练
  -h, --help            显示帮助

其余参数会原样追加到 train.py。
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variants) VARIANTS="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --num-envs) NUM_ENVS="$2"; shift 2 ;;
    --num-env-steps) NUM_ENV_STEPS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --e-warm) E_WARM="$2"; shift 2 ;;
    --e-decay) E_DECAY="$2"; shift 2 ;;
    --checkpoint-interval) CHECKPOINT_INTERVAL="$2"; shift 2 ;;
    --no-save-checkpoints) SAVE_CHECKPOINTS=0; shift ;;
    --algo) ALGO="$2"; shift 2 ;;
    --task) TASK="$2"; shift 2 ;;
    --no-headless) HEADLESS=0; shift ;;
    --keep-going) KEEP_GOING=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ ! -x "${ISAACLAB_SH}" && ! -f "${ISAACLAB_SH}" ]]; then
  echo "[ERROR] 找不到 isaaclab.sh: ${ISAACLAB_SH}" >&2
  exit 1
fi

mkdir -p "${OUT_ROOT}"
MASTER_LOG="${OUT_ROOT}/ablation_runs.log"
{
  echo "==== CenterYard ablation $(date '+%F %T') ===="
  echo "out_root=${OUT_ROOT}"
  echo "variants=${VARIANTS}"
  echo "num_envs=${NUM_ENVS} num_env_steps=${NUM_ENV_STEPS} seed=${SEED}"
  echo "e_warm=${E_WARM} e_decay=${E_DECAY} algo=${ALGO}"
  echo "save_checkpoints=${SAVE_CHECKPOINTS} checkpoint_interval=${CHECKPOINT_INTERVAL}"
} | tee -a "${MASTER_LOG}"

# variant -> flags
# Hierarchical hold: always on (1 Hz cooperation_skill hold).
build_variant_flags() {
  local name="$1"
  case "${name}" in
    A0)
      VARIANT_FLAGS=(
        --no-midpoint_actor_train
        --no-door_phase_all_hold
        --no-lateral_shaping
      )
      DEMO_FLAGS=()
      ;;
    A1)
      VARIANT_FLAGS=(
        --midpoint_actor_train
        --door_phase_all_hold
        --no-lateral_shaping
      )
      DEMO_FLAGS=()
      ;;
    A2)
      VARIANT_FLAGS=(
        --midpoint_actor_train
        --door_phase_all_hold
        --lateral_shaping
      )
      DEMO_FLAGS=()
      ;;
    Full|FULL|full)
      name="Full"
      VARIANT_FLAGS=(
        --midpoint_actor_train
        --door_phase_all_hold
        --lateral_shaping
      )
      DEMO_FLAGS=(
        --imitation_warmup
        --imitation_warmup_episodes "${E_WARM}"
        --imitation_warmup_decay_episodes "${E_DECAY}"
      )
      ;;
    *)
      echo "[ERROR] 未知变体: ${name}（可选 A0,A1,A2,Full）" >&2
      return 1
      ;;
  esac
  VARIANT_NAME="${name}"
}

IFS=',' read -r -a VARIANT_ARR <<< "${VARIANTS}"
FAILED=0

for raw in "${VARIANT_ARR[@]}"; do
  v="$(echo "${raw}" | xargs)"
  [[ -z "${v}" ]] && continue
  if ! build_variant_flags "${v}"; then
    FAILED=1
    [[ "${KEEP_GOING}" -eq 1 ]] && continue || exit 1
  fi

  RUN_DIR="${OUT_ROOT}/${VARIANT_NAME}"
  mkdir -p "${RUN_DIR}"
  MANIFEST="${RUN_DIR}/ablation_config.json"
  cat > "${MANIFEST}" <<EOF
{
  "variant": "${VARIANT_NAME}",
  "hierarchical_hold": true,
  "mid_hold_densify": $([[ "${VARIANT_NAME}" == "A0" ]] && echo false || echo true),
  "door_band_all_hold": $([[ "${VARIANT_NAME}" == "A0" ]] && echo false || echo true),
  "lateral_shaping": $([[ "${VARIANT_NAME}" == "A0" || "${VARIANT_NAME}" == "A1" ]] && echo false || echo true),
  "demo_warmup_anneal": $([[ "${VARIANT_NAME}" == "Full" ]] && echo true || echo false),
  "num_envs": ${NUM_ENVS},
  "num_env_steps": ${NUM_ENV_STEPS},
  "seed": ${SEED},
  "e_warm": ${E_WARM},
  "e_decay": ${E_DECAY},
  "task": "${TASK}",
  "algorithm": "${ALGO}",
  "log_dir": "${RUN_DIR}",
  "save_checkpoints": $([[ "${SAVE_CHECKPOINTS}" -eq 1 ]] && echo true || echo false),
  "checkpoint_interval": ${CHECKPOINT_INTERVAL}
}
EOF

  CMD=(
    "${ISAACLAB_SH}" -p "${TRAIN_PY}"
    --task "${TASK}"
    --algorithm "${ALGO}"
    --num_envs "${NUM_ENVS}"
    --num_env_steps "${NUM_ENV_STEPS}"
    --seed "${SEED}"
    --exp_name "${VARIANT_NAME}"
    --log_dir "${RUN_DIR}"
  )
  if [[ "${HEADLESS}" -eq 1 ]]; then
    CMD+=(--headless)
  fi
  if [[ "${SAVE_CHECKPOINTS}" -eq 1 ]]; then
    CMD+=(--save_checkpoints --checkpoint_interval "${CHECKPOINT_INTERVAL}")
  fi
  CMD+=("${VARIANT_FLAGS[@]}")
  if [[ ${#DEMO_FLAGS[@]} -gt 0 ]]; then
    CMD+=("${DEMO_FLAGS[@]}")
  fi
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
  fi

  echo "" | tee -a "${MASTER_LOG}"
  echo "----- [${VARIANT_NAME}] $(date '+%F %T') -----" | tee -a "${MASTER_LOG}"
  echo "log_dir=${RUN_DIR}" | tee -a "${MASTER_LOG}"
  printf 'CMD:' | tee -a "${MASTER_LOG}"
  printf ' %q' "${CMD[@]}" | tee -a "${MASTER_LOG}"
  echo | tee -a "${MASTER_LOG}"

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] skip training ${VARIANT_NAME}" | tee -a "${MASTER_LOG}"
    continue
  fi

  set +e
  (
    cd "${REPO_ROOT}"
    "${CMD[@]}"
  )
  status=$?
  set -e

  if [[ ${status} -ne 0 ]]; then
    echo "[FAIL] ${VARIANT_NAME} exit=${status}" | tee -a "${MASTER_LOG}"
    FAILED=1
    [[ "${KEEP_GOING}" -eq 1 ]] || exit "${status}"
  else
    echo "[OK] ${VARIANT_NAME}" | tee -a "${MASTER_LOG}"
  fi
done

echo "" | tee -a "${MASTER_LOG}"
if [[ "${FAILED}" -ne 0 ]]; then
  echo "消融队列结束：有失败项。详见 ${MASTER_LOG}" | tee -a "${MASTER_LOG}"
  exit 1
fi
echo "消融队列全部完成。根目录: ${OUT_ROOT}" | tee -a "${MASTER_LOG}"
