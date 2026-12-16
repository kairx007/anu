#!/usr/bin/env bash
# Usage: scripts/verify-deploy.sh https://<distribution>.cloudfront.net
set -euo pipefail
url=${1:?pass the site URL}
failed=0
headers() { curl -sS -D - -o /dev/null -H 'Accept-Encoding: br,gzip' "$1" | tr -d '\r' | tr '[:upper:]' '[:lower:]'; }
check() { # label, headers, pattern
  if grep -qE "$3" <<<"$2"; then echo "ok    $1"; else echo "FAIL  $1"; failed=1; fi
}
page=$(headers "$url/")
check 'page is served' "$page" '^http/[0-9.]+ 200'
check 'page is not cached for long' "$page" '^cache-control: no-cache'
weights=$(headers "$url/models/quick/s3/detector/group1-shard1of1.bin.gz")
check 'weights are served' "$weights" '^content-type: application/octet-stream'
if grep -q '^content-encoding' <<<"$weights"; then echo 'FAIL  weights have a content-encoding'; failed=1; fi
check 'model.json is compressed' "$(headers "$url/models/quick/s3/detector/model.json")" '^content-encoding: br'
script=$(curl -sS "$url/" | grep -oE '/assets/[^"]+\.js' | head -1)
check 'app script is compressed' "$(headers "$url$script")" '^content-encoding: br'
check 'http redirects to https' "$(headers "http://${url#https://}/")" '^location: https://'
exit $failed
