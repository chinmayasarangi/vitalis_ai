#!/usr/bin/env bash
# Gives the Pi a stable public-looking name that always points at its CURRENT address, whatever Wi-Fi it joins, so Google
# sign-in (which refuses hackteam.local and bare IPs) always has the same return address.
#   bash deployment/pi/setup-duckdns.sh <subdomain> <duckdns-token>        e.g.  vitalis  xxxxxxxx-xxxx-...
# One-time, free: sign in at https://www.duckdns.org, create the subdomain, copy the token. Then in Google Cloud Console add
#   https://<subdomain>.duckdns.org:8443/api/auth/google/callback   as an authorised redirect URI.
set -euo pipefail
SUB="${1:?subdomain}"; TOKEN="${2:?duckdns token}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NAME="$SUB.duckdns.org"; PORT="${HVA_HTTPS_PORT:-8443}"

sudo install -m 600 /dev/null /etc/vitalis-duckdns.env
printf 'DUCK_SUB=%s\nDUCK_TOKEN=%s\n' "$SUB" "$TOKEN" | sudo tee /etc/vitalis-duckdns.env >/dev/null
sudo tee /usr/local/bin/vitalis-duckdns >/dev/null <<'SCRIPT'
#!/bin/sh
# point <sub>.duckdns.org at this device's current LAN address (re-run on every network change and every 2 minutes)
. /etc/vitalis-duckdns.env
IP=$(ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -1)
[ -n "$IP" ] || exit 0
OUT=$(curl -fsS --max-time 20 "https://www.duckdns.org/update?domains=$DUCK_SUB&token=$DUCK_TOKEN&ip=$IP") || exit 1
echo "duckdns $DUCK_SUB -> $IP: $OUT"
SCRIPT
sudo chmod 755 /usr/local/bin/vitalis-duckdns
sudo tee /etc/systemd/system/vitalis-duckdns.service >/dev/null <<'UNIT'
[Unit]
Description=Point the Vitalis AI name at this device's current address
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
ExecStart=/usr/local/bin/vitalis-duckdns
UNIT
sudo tee /etc/systemd/system/vitalis-duckdns.timer >/dev/null <<'UNIT'
[Unit]
Description=Keep the Vitalis AI name current
[Timer]
OnBootSec=20
OnUnitActiveSec=120
[Install]
WantedBy=timers.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now vitalis-duckdns.timer
sudo systemctl start vitalis-duckdns.service || true
journalctl -u vitalis-duckdns -n 2 --no-pager | tail -2

# the app: Google return address + the names that may receive the signed-in session + a certificate that covers the name
ENVF="$ROOT/config/.env"
sed -i '/^HVA_PUBLIC_URL=/d;/^HVA_HANDOFF_HOSTS=/d' "$ENVF"
printf 'HVA_PUBLIC_URL=https://%s:%s\nHVA_HANDOFF_HOSTS=["%s.local"]\n' "$NAME" "$PORT" "$(hostname)" >> "$ENVF"
IPS="$(hostname -I)"; SAN="DNS:localhost,DNS:$(hostname),DNS:$(hostname).local,DNS:$NAME,IP:127.0.0.1"
for ip in $IPS; do [[ "$ip" == *.* ]] && SAN="$SAN,IP:$ip"; done
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -keyout "$ROOT/config/tls/key.pem" -out "$ROOT/config/tls/cert.pem" \
  -subj "/CN=$(hostname)/O=Vitalis AI" -addext "subjectAltName=$SAN" 2>/dev/null
chmod 600 "$ROOT/config/tls/key.pem"
sudo systemctl restart vitalis
echo
echo "Done. Main address:  https://$(hostname).local:$PORT   (Google button included)"
echo "Add this authorised redirect URI in Google Cloud Console (once):  https://$NAME:$PORT/api/auth/google/callback"
