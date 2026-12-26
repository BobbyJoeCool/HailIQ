#!/usr/bin/env bash
# Send the private model catalog to the server and load it, without git.
#
#   deploy/push-models.sh [file]        (default: config/models.yaml)
#
# Checks the file here and again on the server (which may run a different version), keeps the
# replaced catalog there as config/models.yaml.previous, swaps the new one in and reloads
# HailIQ. If either check fails, the server's catalog is left as it was.
#
# Settings: HAILIQ_HOST  ssh name of the server (default: voyager)
#           HAILIQ_DIR   the repo's path there, from the home directory (default: hailiq)
set -euo pipefail

host=${HAILIQ_HOST:-voyager}
dir=${HAILIQ_DIR:-hailiq}
file=$(realpath "${1:-$(dirname "$0")/../config/models.yaml}")
cd "$(dirname "$0")/.."

# Prints a one-line summary, or the mistake it found.
check='
import sys
from pathlib import Path
from hailiq.catalog import load_catalog
try:
    catalog = load_catalog(Path(sys.argv[1]))
except Exception as exc:
    sys.exit(f"Not a valid catalog: {exc}")
print(f"{len(catalog.all_aliases())} aliases, {len(catalog.models())} models")
'

echo "Checking $file"
uv run --quiet python -c "$check" "$file"

# A name of its own, so two pushes at once can't swap in each other's unchecked file.
staged=models.yaml.new-$(date +%s)-$$-$RANDOM
echo "Sending it to $host"
scp -q "$file" "$host:$dir/config/$staged"

# The quoted heredoc runs on the server. Commands in it read /dev/null, because docker would
# otherwise swallow the rest of the script from stdin.
ssh "$host" bash -s -- "$(printf '%q' "$dir")" "$staged" "$(printf '%q' "$check")" <<'REMOTE'
set -euo pipefail
cd "$1"
new=config/$2
trap 'rm -f "$new"' EXIT
# The container runs as another user, so the file must be readable by everyone.
chmod 644 "$new"
docker compose exec -T hailiq python -c "$3" "/app/$new" < /dev/null

# One push at a time from here: keep the old file, swap, reload, confirm.
exec 9> config/models.yaml.lock
flock -w 60 9 || { echo "Another push is still running." >&2; exit 1; }
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
# Prints the reload results HailIQ has logged since this push started.
reloads() {
  docker compose logs --no-color --since "$start" hailiq < /dev/null 2>&1 |
    grep -E "Config reloaded|Config reload failed" || true
}
# Log times are only good to the second, so also skip any result that was already there.
before=$(reloads | wc -l)
[ ! -f config/models.yaml ] || cp -p config/models.yaml config/models.yaml.previous
mv -f "$new" config/models.yaml
docker compose kill -s HUP hailiq < /dev/null
# A reload also reads the app registry and keys, so confirm it from the log.
for _ in 1 2 3 4 5 6 7 8 9 10; do
  result=$(reloads | tail -n "+$((before + 1))" | head -n 1)
  case $result in
    *"Config reload failed"*) break ;;
    *"Config reloaded"*) echo "HailIQ loaded the new catalog."; exit 0 ;;
  esac
  sleep 1
done
echo "The new catalog is in place, but HailIQ did not confirm loading it." >&2
echo "Check: docker compose logs hailiq. The one before is config/models.yaml.previous." >&2
exit 1
REMOTE
