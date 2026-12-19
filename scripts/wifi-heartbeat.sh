#!/bin/sh
# Wi-Fi heartbeat for the Pi in a mesh (e.g. several FRITZ!Boxes).
#
# When the mesh moves the Pi to another access point, the network kept sending its
# IPv4 traffic to the old one for minutes: dashboard and ssh unreachable while IPv6
# still worked. A tiny ping to the router every few seconds teaches the mesh the new
# place at once. No root needed; `make deploy` installs and restarts it as the
# systemd user service wifi-heartbeat (scripts/wifi-heartbeat.service).
#
# Interval in seconds as the first argument (default 10).
interval="${1:-10}"
while :; do
  gw=$(ip -4 route show default 2>/dev/null | awk '{print $3; exit}')
  if [ -n "$gw" ]; then
    ping -c 1 -W 1 -q "$gw" >/dev/null 2>&1
  fi
  sleep "$interval"
done
