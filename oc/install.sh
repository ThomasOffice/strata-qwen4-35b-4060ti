#!/usr/bin/bash
# 安装 nvidia-oc 持久化（需 root）
#   sudo bash install.sh
set -euo pipefail

SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if [[ ${EUID:-$(id -u)} -ne 0 ]]; then
  echo "请用 root 运行: sudo bash $0" >&2
  exit 1
fi

# 依赖检查: nvidia-oc 用 python3 + ctypes 直接调 NVML，不需要 X / nvidia-settings
for dep in /usr/bin/python3 /usr/bin/nvidia-smi; do
  [[ -x $dep ]] || { echo "[install] 缺少依赖: $dep" >&2; exit 1; }
done
python3 -c 'import ctypes; ctypes.CDLL("libnvidia-ml.so.1")' 2>/dev/null ||
  { echo "[install] 找不到 libnvidia-ml.so.1（驱动未装好？）" >&2; exit 1; }

install -D -m 0755 "$SRC/nvidia-oc" /usr/local/bin/nvidia-oc
install -D -m 0644 "$SRC/nvidia-oc.service" /etc/systemd/system/nvidia-oc.service
install -D -m 0755 "$SRC/system-sleep-nvidia-oc" /etc/systemd/system-sleep/nvidia-oc

if [[ -e /etc/nvidia-oc.conf ]]; then
  echo "[install] /etc/nvidia-oc.conf 已存在，保留你现有的配置（未覆盖）"
else
  install -D -m 0644 "$SRC/nvidia-oc.conf" /etc/nvidia-oc.conf
  echo "[install] 已写入 /etc/nvidia-oc.conf"
fi

systemctl daemon-reload
systemctl enable nvidia-oc.service

echo
echo "[install] 完成。当前状态："
/usr/local/bin/nvidia-oc status

cat <<'EOF'

下一步：
  1) 立即应用并验证服务能跑通：
       sudo systemctl reset-failed nvidia-oc.service
       sudo systemctl start nvidia-oc.service
       journalctl -u nvidia-oc.service -n 25 --no-pager
     期望日志：核心偏移 +150 MHz / 显存偏移 +3500 MT/s / 功耗墙 182 W，
     以及两行“校验 … OK”（核心上限 3105→3255，显存上限 9001→10751）。
  2) 验证开机持久化：
       sudo reboot   # 起来后执行: nvidia-oc status
  3) 应急复位（任选其一）：
       sudo nvidia-oc reset                        # 立即恢复出厂
       sudo systemctl disable --now nvidia-oc.service
       sudo rm /etc/nvidia-oc.conf                 # 服务整体跳过（救援模式也能做）
EOF
