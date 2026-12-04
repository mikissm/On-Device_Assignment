set -eu
umask 077
tmpfile=$(mktemp)
trap 'rm -f "$tmpfile"' EXIT
curl -fsS --connect-timeout 8 --max-time 120 -o "$tmpfile" http://100.83.125.93:51339/a6a78c612e6e0208f73411f896395aed
echo "ae941a7dc228866b8ee74765df59dc26e7247fb5c23b35b656707d9b57927c89  $tmpfile" | sha256sum -c -
mkdir -p 'data/Jetson ERP'
tar -xzf "$tmpfile" -C 'data/Jetson ERP'
ls 'data/Jetson ERP/sets'