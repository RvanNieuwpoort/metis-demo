#!/usr/bin/env bash
# Install the RTL-SDR Blog driver (librtlsdr fork with RTL-SDR Blog V4 / R828D support) on
# Ubuntu/Debian -- on the board *or* on a normal PC (incl. WSL2 with usbipd, see
# docs/user/06-dev-mode.md#using-a-real-sdr-on-a-pc).
#
#   bash deploy/install_rtlsdr.sh
set -euo pipefail

echo "== build dependencies"
sudo apt-get update
sudo apt-get install -y git cmake build-essential pkg-config libusb-1.0-0-dev

echo "== rtl-sdr-blog driver"
sudo apt-get purge -y librtlsdr0 librtlsdr-dev rtl-sdr 2>/dev/null || true
SRC=$(mktemp -d)
git clone --depth 1 https://github.com/rtlsdrblog/rtl-sdr-blog "$SRC/rtl-sdr-blog"
cmake -S "$SRC/rtl-sdr-blog" -B "$SRC/build" -DINSTALL_UDEV_RULES=ON -DDETACH_KERNEL_DRIVER=ON
cmake --build "$SRC/build" -j"$(nproc)"
sudo cmake --install "$SRC/build"
sudo ldconfig
rm -rf "$SRC"

echo "== blacklist the DVB-T kernel driver"
echo 'blacklist dvb_usb_rtl28xxu' | sudo tee /etc/modprobe.d/blacklist-rtlsdr.conf >/dev/null
sudo modprobe -r dvb_usb_rtl28xxu 2>/dev/null || true
sudo usermod -aG plugdev "$USER" || true
# udev may not run under WSL; reload rules where it does
sudo udevadm control --reload-rules 2>/dev/null && sudo udevadm trigger 2>/dev/null || true

echo "== check"
timeout 5 rtl_test -t || echo "WARNING: rtl_test failed - is the dongle plugged in (and attached to WSL)?"
echo "Done. Log out and in again (plugdev group) and re-plug the dongle."
