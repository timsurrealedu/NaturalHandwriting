#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="/opt/nh-bot"
REPO_DIR="${APP_ROOT}/repo"
VENV_DIR="${APP_ROOT}/.venv"

mkdir -p "${APP_ROOT}/keyring" "${APP_ROOT}/config" "${APP_ROOT}/state" "${APP_ROOT}/data"
chmod 700 "${APP_ROOT}/keyring" "${APP_ROOT}/config"

if [ ! -x "${VENV_DIR}/bin/python" ]; then
    python3 -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/pip" install -q --upgrade pip
"${VENV_DIR}/bin/pip" install -q -r "${REPO_DIR}/deploy/oci/requirements-bot.txt"

if [ -f "${REPO_DIR}/deploy/oci/nh-bot.service" ]; then
    sudo install -m 0644 "${REPO_DIR}/deploy/oci/nh-bot.service" /etc/systemd/system/nh-bot.service
    sudo systemctl daemon-reload
fi

echo "OCI install complete. Service installed but NOT started."
echo "Next:"
echo "  1) Create /etc/oci-homelab/nh-bot.env (chmod 600) with GEMINI_API_KEY=..."
echo "  2) Authorize colab once as ubuntu:"
echo "     PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring XDG_DATA_HOME=/opt/nh-bot/keyring XDG_CONFIG_HOME=/opt/nh-bot/config /opt/nh-bot/.venv/bin/colab usage"
echo "  3) Start service: sudo systemctl enable --now nh-bot.service"
