#!/usr/bin/env bash
# Stage 1 (B): SOT + P2. Komutlar: train | resume | shell
# train: ön kontroller ve epoch süresi ölçümü eğitimin içinde; kural (karar tablosu) otomatik uygulanır.
set -uo pipefail
# Docker'da conda ortamı 'sb'; Colab'da (conda yok) PATH'teki python kullanılır.
if [ -f /opt/conda/etc/profile.d/conda.sh ]; then source /opt/conda/etc/profile.d/conda.sh && conda activate sb; fi
cd "${TIRJDE_REPO:-/workspace/tir-jde}"
export TIRJDE_WORK="${TIRJDE_WORK:-/out}" TIRJDE_BASELINES="${TIRJDE_BASELINES:-/out/baselines}"
# 12 GB'lık kartta parçalanma kaynaklı OOM'u azaltır
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$TIRJDE_WORK" "$TIRJDE_BASELINES"
# İnternetsiz çalışma: imajdaki fork ve SOT ağırlığı, /out altında yoksa oraya konur (varsa dokunulmaz).
if [ -d /opt/sb/.git ] && [ ! -d "$TIRJDE_BASELINES/common_detector/.git" ]; then
  echo "[docker] fork imajdan kopyalanıyor"; cp -a /opt/sb "$TIRJDE_BASELINES/common_detector"
fi
if [ -d /opt/seed/weights ]; then
  mkdir -p "$TIRJDE_BASELINES/weights"
  for f in /opt/seed/weights/*; do
    [ -e "$TIRJDE_BASELINES/weights/$(basename "$f")" ] || { echo "[docker] ağırlık kopyalanıyor: $(basename "$f")"; cp "$f" "$TIRJDE_BASELINES/weights/"; }
  done
fi
STATE="$TIRJDE_WORK/stage1_state.env"
EXP=final_stage1_bsb

run() {  # epochs step batch max_hours resume
  local marker; marker="$(mktemp)"
  python -m tir_jde.pipeline train-detector "$EXP" seed=0 ${TAG:+tag="$TAG"} \
    model.detector.epochs="$1" model.detector.frame_step="$2" model.detector.batch="$3" \
    model.detector.guards.max_epoch_hours="$4" model.detector.resume="$5"
  local code=$?
  GUARD="$(find "$TIRJDE_WORK" -name guard.json -newer "$marker" 2>/dev/null | head -1)"
  rm -f "$marker"
  return $code
}

reason() { python - "$1" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1])); info=d.get("info")
    print(d["reason"], info.get("projected_epoch_hours","") if isinstance(info, dict) else "")
except Exception: print("none ")
PY
}

case "${1:-train}" in
  train|resume)
    EPOCHS=15; STEP=2; BATCH="${BATCH:-8}"; MAXH=2.4; RESUME=false
    [ "$1" = resume ] && [ -f "$STATE" ] && source "$STATE" && RESUME=true
    for attempt in 1 2 3 4 5 6; do
      echo "[docker] deneme $attempt: epochs=$EPOCHS frame_step=$STEP batch=$BATCH max_epoch_h=$MAXH resume=$RESUME"
      printf 'EPOCHS=%s\nSTEP=%s\nBATCH=%s\nMAXH=%s\n' "$EPOCHS" "$STEP" "$BATCH" "$MAXH" > "$STATE"
      GUARD=""
      run "$EPOCHS" "$STEP" "$BATCH" "$MAXH" "$RESUME" && { echo "[docker] eğitim bitti"; exit 0; }
      read -r WHY HOURS <<<"$(reason "$GUARD")"
      case "$WHY" in
        oom)  BATCH=$((BATCH/2)); [ "$BATCH" -lt 2 ] && { echo "[docker] OOM: batch 2'de bile sığmadı"; exit 1; }
              RESUME=false ;;
        time) if python -c "import sys; sys.exit(0 if float('$HOURS')<=3.0 and $EPOCHS==15 else 1)"; then
                EPOCHS=12; MAXH=3.0
              else EPOCHS=12; STEP=3; MAXH=0; fi
              RESUME=false ;;
        nan|preflight) echo "[docker] DURDU ($WHY): $GUARD"; exit 2 ;;
        *)    echo "[docker] beklenmeyen çıkış; 'resume' ile last.pt'den devam edilebilir"; exit 3 ;;
      esac
    done
    echo "[docker] deneme sınırı doldu"; exit 4 ;;
  shell) exec bash ;;
  *) exec "$@" ;;
esac
