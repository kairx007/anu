#!/usr/bin/env bash
# Creates or updates the site stack, builds the app and uploads it. Needs `aws login`.
set -euo pipefail
cd "$(dirname "$0")/.."
stack=${STACK:-anu-site}

aws cloudformation deploy --stack-name "$stack" --template-file infra/static-site.yaml \
  --no-fail-on-empty-changeset
output() {
  aws cloudformation describe-stacks --stack-name "$stack" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}
bucket=$(output BucketName)

(cd web && npm ci --silent && npm run build)
node scripts/check-size.mjs web/dist quick=models/quick/small full=models/full/s2

forever='public,max-age=31536000,immutable'
# Only assets/ has hashed names, so only those may be cached for good.
aws s3 sync web/dist/assets "s3://$bucket/assets" --exclude '*.wasm' --cache-control "$forever"
aws s3 sync web/dist/assets "s3://$bucket/assets" --exclude '*' --include '*.wasm' \
  --content-type application/wasm --cache-control "$forever"
# Weights stay gzipped and carry no Content-Encoding: the app inflates them.
aws s3 sync web/dist/models "s3://$bucket/models" --exclude '*.bin.gz' --cache-control no-cache --delete
aws s3 sync web/dist/models "s3://$bucket/models" --exclude '*' --include '*.bin.gz' \
  --content-type application/octet-stream --cache-control no-cache
for file in web/dist/*; do
  [ -f "$file" ] && aws s3 cp "$file" "s3://$bucket/" --cache-control no-cache
done

aws cloudfront create-invalidation --distribution-id "$(output DistributionId)" --paths '/*' >/dev/null
echo "live at $(output Url)"
