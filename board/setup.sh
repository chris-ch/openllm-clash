#!/usr/bin/env bash
# Prepares Ubuntu on the KR260, see `./openllm setup`. Running it again changes nothing. With --undo, takes it back.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
settings=${SETTINGS:-/etc/default/flash-kernel}
firmware=${FIRMWARE:-/lib/firmware/xilinx}
boot_script=${BOOT_SCRIPT:-/boot/firmware/boot.scr.uimg}

option=mem=2047M
if [[ ${1:-} == --undo ]]; then
  sed -i "/^LINUX_KERNEL_CMDLINE=/s/ $option//" "$settings"
  flash-kernel
  if grep -qa "$option" "$boot_script"; then echo "error: $option is still in $boot_script" >&2; exit 1; fi
  for chip in firmware/*/; do rm -rf "${firmware:?}/$(basename "$chip")"; done
  rm -f "$settings.before-openllm"
  echo "Linux gets all its memory back when you restart the board: sudo reboot"
  exit
fi

mkdir -p "$firmware"
cp -r firmware/* "$firmware/"

# Linux fills the memory from below, so this limit leaves the upper half to the chip. The lower half has 2,047 MB that
# Linux can use; 2,048 would give it the first megabyte of the upper half.
if ! grep -q "^LINUX_KERNEL_CMDLINE=\"[^\"]*$option" "$settings"; then
  grep -q '^LINUX_KERNEL_CMDLINE="[^"]*"$' "$settings" || { echo "error: no LINUX_KERNEL_CMDLINE in $settings" >&2; exit 1; }
  cp "$settings" "$settings.before-openllm"
  sed -i "s/^LINUX_KERNEL_CMDLINE=\"\([^\"]*\)\"\$/LINUX_KERNEL_CMDLINE=\"\1 $option\"/" "$settings"
fi
flash-kernel
grep -qa "$option" "$boot_script" || { echo "error: $option did not reach $boot_script" >&2; exit 1; }
echo "Ready. Restart the board now: sudo reboot"
