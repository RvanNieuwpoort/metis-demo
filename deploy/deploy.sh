#!/usr/bin/env bash
# Deploy the demo from your PC to the board and (re)start it.
#
#   deploy/deploy.sh user@board-ip
#
# Environment overrides:
#   REMOTE_DIR    install directory on the board        (default /opt/rfi-demo)
#   VOYAGER_VENV  Voyager SDK venv on the board         (default ~/voyager-sdk/venv of the board user)
#   NO_RESTART=1  copy files only
set -euo pipefail
cd "$(dirname "$0")/.."
BOARD="${1:?usage: deploy/deploy.sh user@board-ip}"
REMOTE_DIR="${REMOTE_DIR:-/opt/rfi-demo}"
RUSER=$(ssh "$BOARD" 'id -un')
VENV="${VOYAGER_VENV:-$(ssh "$BOARD" 'echo $HOME')/voyager-sdk/venv}"

[[ -f models/rfi_unet/model.json ]] || echo "WARNING: models/rfi_unet/model.json missing - compile the model first (docs/user/03-compiling.md)" >&2

echo "== copying to $BOARD:$REMOTE_DIR"
ssh "$BOARD" "sudo mkdir -p '$REMOTE_DIR' && sudo chown '$RUSER' '$REMOTE_DIR'"
rsync -a --delete --exclude __pycache__ rfi viewer deploy pyproject.toml README.md LICENSE "$BOARD:$REMOTE_DIR/"
ssh "$BOARD" "mkdir -p '$REMOTE_DIR/models'"
[[ -d models/rfi_unet ]] && rsync -a --delete models/rfi_unet "$BOARD:$REMOTE_DIR/models/"
for f in models/replay_test.npz models/mobilenet_final.onnx; do   # replay data; CPU model (--device cpu)
  [[ -f "$f" ]] && rsync -a "$f" "$BOARD:$REMOTE_DIR/models/"
done

echo "== installing services (user $RUSER, venv $VENV)"
for svc in rfi-pipeline rfi-web; do
  sed -e "s#@USER@#$RUSER#g" -e "s#@DIR@#$REMOTE_DIR#g" -e "s#@VENV@#$VENV#g" "deploy/$svc.service" \
    | ssh "$BOARD" "sudo tee /etc/systemd/system/$svc.service >/dev/null"
done
ssh "$BOARD" "sudo systemctl daemon-reload && sudo systemctl enable rfi-pipeline rfi-web >/dev/null"

if [[ -z "${NO_RESTART:-}" ]]; then
  ssh "$BOARD" "sudo systemctl restart rfi-pipeline rfi-web"
  sleep 3
  ssh "$BOARD" "systemctl --no-pager --lines=5 status rfi-pipeline rfi-web" || true
fi
HOST="${BOARD#*@}"
echo
echo "Demo: http://$HOST:8000     OpenCV viewer: python viewer/cv_viewer.py --host $HOST"
