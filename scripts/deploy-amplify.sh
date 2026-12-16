#!/usr/bin/env bash
# Builds the app and uploads it to the Amplify app "anu". Needs `aws login`.
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_REGION=${AWS_REGION:-ap-southeast-2}
app=$(aws amplify list-apps --query "apps[?name=='anu'].appId" --output text)
[ -n "$app" ] || { echo "no Amplify app named anu in $AWS_REGION" >&2; exit 1; }

(cd web && npm ci --silent && npm run build)
node scripts/check-size.mjs web/dist tiny=models/tiny quick=models/quick/small full=models/full/s2
zip=$(mktemp -d)/site.zip
(cd web/dist && zip -qr "$zip" .)

read -r job url < <(aws amplify create-deployment --app-id "$app" --branch-name main \
  --query '[jobId,zipUploadUrl]' --output text)
curl -sS -f -T "$zip" "$url" -o /dev/null
aws amplify start-deployment --app-id "$app" --branch-name main --job-id "$job" >/dev/null
while :; do
  status=$(aws amplify get-job --app-id "$app" --branch-name main --job-id "$job" \
    --query job.summary.status --output text)
  [[ $status == PENDING || $status == RUNNING ]] || break
  sleep 5
done
echo "$status  https://main.$app.amplifyapp.com"
[ "$status" = SUCCEED ]
