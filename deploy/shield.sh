#!/bin/bash
set -eu
wq=/sys/devices/virtual/workqueue/cpumask
irq=/proc/irq/default_smp_affinity
state=/run/stereo-v2-shield
umask 077
case "$1" in
 start)
   test "$(cat /sys/devices/system/cpu/online)" = 0-7
   mkdir -p "$state"
   for target in "$wq" "$irq"; do
     value=$(cat "$target")
     printf '%s\n' "$value" > "$state/${target##*/}"
     printf '%x\n' "$((16#$value & 127))" > "$target"
   done ;;
 stop)
   for target in "$wq" "$irq"; do
     cat "$state/${target##*/}" > "$target"
   done ;;
esac
