# AWS deployment: S3 + CloudFront with GitHub Actions

## Goal
Host the static app on AWS: a **private S3 bucket** behind **CloudFront** (HTTPS, HTTP/2 and HTTP/3, compression for text), deployed from `main` by **GitHub Actions using OIDC** (no AWS keys stored anywhere). Correct `Content-Type` and `Cache-Control` for every file type, including `.wasm` and gzipped model weights. Deploy **Mode A "Quick" first** (hour ~3), then redeploy as Full mode lands.

## Project context (the same in every file, so this file stands alone)

**What we are building.** A web app for the Kaya hackathon problem "PS7: Tiny AI vision that runs in the browser on any phone". It opens the phone camera, finds **people** and **hands**, and reads each hand's **gesture** (palm, fist, thumbs up, peace, one finger, or no gesture), entirely inside the browser.

**Hard requirements from the problem statement**

| # | Requirement (organisers' words, shortened) | Our target |
|---|---|---|
| R1 | Vision model under 1 MB | both models together ≈ 0.35–0.45 MB at uint8 (estimate) |
| R2 | Runs fully in the browser (WebAssembly / WebGPU), no image data sent to any server | TensorFlow.js, WebGL backend, wasm fallback; frames never leave the device |
| R3 | Detects a useful target in the live camera feed: a person, hand gestures or product defects | person + hand boxes, 5 gestures + "no gesture" |
| R4 | 10+ fps on a budget Android phone | measured on a real ₹7,000–10,000 phone |
| R5 | Loads and is ready in under 5 s on a slow 3G-speed connection | ~425 KB first load, ~4–5 s on Chrome DevTools "Slow 4G" (estimate) |
| R6 | Keeps working after load with no internet | service worker cache, tested in airplane mode |
| Demo | Phone model named; model size, load time, fps and accuracy; the shrink steps and accuracy at each; comparison with the original unshrunk model | on-screen stats overlay, results table, size-vs-accuracy chart, live model switcher |

**The design in one picture**

```
 camera frame (e.g. 640×480)
    │
    ├─► resize to 352×352 ─► DETECTOR  FastestDet, 2 classes (person, hand)
    │                          ~0.24 M weights, ~0.25–0.34 MB at uint8
    │                          output: 22×22 grid × (1 objectness + 4 box + 2 class)
    │                                    │ decode + non-maximum suppression (NMS)
    │                                    ▼
    │                          person boxes, hand boxes
    │                                    │
    └─► crop each hand from the FULL frame (+20% padding) ◄┘
               │ resize to 96×96
               ▼
          GESTURE CLASSIFIER  tiny CNN, ~80 K weights, ~0.08 MB at uint8
               │ 6 probabilities
               ▼
          average over the last 5 frames ─► label drawn on a canvas
```

**Shrink ladder (what the judges see).** S0 = original big models (YOLO11n + MobileNetV2). S1 = small models (FastestDet + tiny CNN) trained by distillation, fp32. S2 = S1 stored as fp16. S3 = S1 stored as uint8. S4 = uint8 with fixes (mixed precision, outlier clipping, quantisation-aware training if needed). S1b (optional) = FastestDet trained without a teacher, to prove distillation helped.

**Two app modes, switchable in the UI.** Each mode on its own must be under 1 MB and ready in under 5 s; only the selected mode's files load on first visit, the other loads when the user switches.
- **Mode A "Quick"**: the released COCO-pretrained FastestDet, reading only its person output. **No training needed.** Built, measured and deployed first (hours 0–3), so there is always a working demo. Its own ladder: S0 YOLO11n pretrained → S1 FastestDet fp32 → S2 fp16 → S3 uint8.
- **Mode B "Full"**: the trained 2-class detector + gesture classifier above, with the full ladder S0–S4 (+ S1b).

**Where training happens.** All training and dataset work runs in the cloud: Kaggle GPU notebooks (T4), with Google Colab as backup and for the gesture classifier in parallel. Nothing large is downloaded to the laptop. Total GPU time ≈ 4–6 h (estimate).

**Repository:** `anu` (rename freely). Full layout in `00-overview.md`.

**Git rules (full version in `01-git-conventions.md`):** one GitHub issue per work package, one branch per issue named `<type>/<scope>-<short-description>`, Conventional Commit messages, pull request into protected `main`, squash merge. Never use the word "phase" in branch names, commit messages, issue titles or PR titles: name things by what they do.

**Honesty rule:** numbers marked *estimate* are not measured yet. Replace them with measured numbers before anything is shown to judges.

---

## Prerequisites
- `npm run build` produces `web/dist/` with hashed JS/CSS, `index.html`, `sw.js`, `wasm/`, `models/`, `results.json`.
- An AWS account the human controls, AWS CLI v2 configured locally **by the human**.
- Repository on GitHub with `main` protected (file 01).

> **Agent rule:** write the templates, workflow and docs, and validate them locally (`aws cloudformation validate-template` needs credentials, so only if the human runs it; otherwise `cfn-lint`). **Do not create any AWS resource, IAM role, or GitHub secret/variable yourself.** Stop and hand the exact commands to the human. Creating resources may cost money: the human checks the AWS pricing and Free Tier pages first. This plan quotes no prices on purpose.

---

## Theory

### 1. The shape
```
 phone ──HTTPS (h2/h3)──► CloudFront edge ──(OAC, signed)──► S3 bucket (private, no website hosting)
                          │ default *.cloudfront.net certificate → camera works (secure context)
                          │ compresses text (html, js, css, json, wasm) with br/gzip
                          │ caches by path; hashed files cached long
 GitHub Actions ──OIDC token──► AWS STS ──► deploy role ──► s3 sync + CloudFront invalidation
```
- **Why CloudFront in front:** HTTPS (required for `getUserMedia` and service workers), compression, edge caching, HTTP/3.
- **Why OAC and a private bucket:** the bucket is never public; only this distribution may read it (bucket policy condition on the distribution ARN).
- **Why OIDC:** GitHub issues a short-lived signed token per workflow run; AWS trusts it only for this repo and branch (`sub` = `repo:OWNER/REPO:ref:refs/heads/main`, `aud` = `sts.amazonaws.com`). No long-lived keys exist to leak.

### 2. Compression facts (AWS CloudFront docs, "Serving compressed files")
- CloudFront compresses objects from 1,000 to 10,000,000 bytes, needs `Content-Length`, requires the viewer's `Accept-Encoding` gzip/br, and the cache policy must enable Gzip/Brotli with compression on. It prefers Brotli when both are allowed.
- It compresses listed types (including `application/javascript`, `text/html`, `text/css`, `application/json`, `application/wasm`) but **not** `application/octet-stream`.
- If the origin object already has `Content-Encoding`, CloudFront serves it as is.

So: model weights are uploaded as `*.bin.gz` with `Content-Type: application/octet-stream` and **no** `Content-Encoding`; the browser inflates them (file 10). `model.json` and `.wasm` are compressed by CloudFront.

### 3. Caching plan
| Path | Content-Type | Cache-Control |
|---|---|---|
| `/assets/*` (hashed JS/CSS) | from extension | `public, max-age=31536000, immutable` |
| `/models/**/model.json` | `application/json` | `public, max-age=31536000, immutable` (folders are versioned) |
| `/models/**/*.bin.gz` | `application/octet-stream` | `public, max-age=31536000, immutable` |
| `/wasm/*.wasm` | `application/wasm` | `public, max-age=31536000, immutable` |
| `/results.json` | `application/json` | `no-cache` |
| `/index.html`, `/sw.js` | `text/html`, `text/javascript` | `no-cache` |

Model folders must be versioned (e.g. `/models/v1/...` or a content hash) so `immutable` is safe. If not versioned yet, use `no-cache` for models until they are.

---

## Tasks

### 1. `infra/static-site.yaml` (CloudFormation)
Resources (write, don't deploy):
- `SiteBucket` — `AWS::S3::Bucket`, `PublicAccessBlockConfiguration` all true, `BucketEncryption` SSE-S3, `OwnershipControls` BucketOwnerEnforced.
- `SiteOAC` — `AWS::CloudFront::OriginAccessControl`, `SigningBehavior: always`, `SigningProtocol: sigv4`, `OriginAccessControlOriginType: s3`.
- `SiteDistribution` — `AWS::CloudFront::Distribution`: origin = bucket regional domain name with the OAC and empty `S3OriginConfig.OriginAccessIdentity`; `DefaultRootObject: index.html`; `HttpVersion: http2and3`; `ViewerProtocolPolicy: redirect-to-https`; `Compress: true`; `CachePolicyId` = AWS managed **CachingOptimized** (`658327ea-f89d-4fab-a63d-7e88639e58f6`, verify in the CloudFront console "Policies" page), which respects origin `Cache-Control` within its TTL range and enables gzip and Brotli; default `*.cloudfront.net` certificate; `PriceClass` chosen by the human (cheaper classes serve fewer regions).
- `SiteBucketPolicy` — allow `s3:GetObject` to principal `cloudfront.amazonaws.com` with condition `AWS:SourceArn` = the distribution ARN.
- Outputs: bucket name, distribution ID, distribution domain name.

Optional, only if WASM threads are wanted later: a response headers policy adding `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. Not needed for the WebGL path.

### 2. `infra/github-oidc-role.yaml`
- Parameter `CreateOIDCProvider` (an account has at most one provider for `token.actions.githubusercontent.com`; reuse it if it exists).
- `AWS::IAM::OIDCProvider` (conditional): URL `https://token.actions.githubusercontent.com`, client ID `sts.amazonaws.com`.
- `DeployRole` with trust policy:
  ```json
  { "Effect": "Allow",
    "Principal": { "Federated": "arn:aws:iam::ACCOUNT_ID:oidc-provider/token.actions.githubusercontent.com" },
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {
      "StringEquals": { "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
                        "token.actions.githubusercontent.com:sub": "repo:OWNER/REPO:ref:refs/heads/main" } } }
  ```
- Least-privilege policy: `s3:ListBucket` on the bucket; `s3:PutObject`, `s3:DeleteObject`, `s3:GetObject` on `bucket/*`; `cloudfront:CreateInvalidation` on the distribution ARN. Nothing else.

### 3. Human runbook (`docs/deploy/runbook.md`)
Commands the **human** runs after reading the pricing pages:
```bash
aws cloudformation deploy --stack-name tvw-site --template-file infra/static-site.yaml
aws cloudformation deploy --stack-name tvw-github-oidc --template-file infra/github-oidc-role.yaml \
  --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides GitHubRepo=OWNER/REPO BucketName=<out> DistributionId=<out> CreateOIDCProvider=true
aws cloudformation describe-stacks --stack-name tvw-site --query "Stacks[0].Outputs"
```
Then in GitHub repo settings → Variables (not secrets; these are not secret): `AWS_REGION`, `AWS_DEPLOY_ROLE_ARN`, `SITE_BUCKET`, `CF_DISTRIBUTION_ID`. Suggest the human also sets an AWS Budgets alert.

### 4. `.github/workflows/deploy.yml`
```yaml
name: deploy
on:
  push: { branches: [main] }
  workflow_dispatch:
permissions:
  id-token: write      # needed for OIDC
  contents: read
concurrency: { group: deploy, cancel-in-progress: false }
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment: production
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-node@v7
        with: { node-version: 22, cache: npm, cache-dependency-path: web/package-lock.json }
      - run: npm ci && npm run build
        working-directory: web
      - run: node scripts/check-size.mjs web/dist quick=models/quick/s3 full=models/full/s3
      - uses: aws-actions/configure-aws-credentials@v6
        with:
          role-to-assume: ${{ vars.AWS_DEPLOY_ROLE_ARN }}
          aws-region: ${{ vars.AWS_REGION }}
      - name: Upload long-cached files
        run: |
          aws s3 sync web/dist s3://${{ vars.SITE_BUCKET }} --delete \
            --exclude "index.html" --exclude "sw.js" --exclude "results.json" \
            --exclude "*.wasm" --exclude "*.bin.gz" \
            --cache-control "public,max-age=31536000,immutable"
          aws s3 sync web/dist s3://${{ vars.SITE_BUCKET }} --exclude "*" --include "*.wasm" \
            --content-type application/wasm --cache-control "public,max-age=31536000,immutable"
          aws s3 sync web/dist s3://${{ vars.SITE_BUCKET }} --exclude "*" --include "*.bin.gz" \
            --content-type application/octet-stream --cache-control "public,max-age=31536000,immutable"
      - name: Upload no-cache files
        run: |
          for f in index.html sw.js results.json; do
            aws s3 cp "web/dist/$f" "s3://${{ vars.SITE_BUCKET }}/$f" --cache-control "no-cache"
          done
      - name: Invalidate entry points
        run: |
          aws cloudfront create-invalidation --distribution-id ${{ vars.CF_DISTRIBUTION_ID }} \
            --paths /index.html /sw.js /results.json
```
Notes for the agent:
- Check the latest major versions of the actions at build time (`actions/checkout`, `actions/setup-node`, `aws-actions/configure-aws-credentials`) and pin them; the versions above were current when this plan was written.
- `aws s3 sync` guesses `Content-Type` from the extension; `.mjs`, `.wasm` and `.gz` are the usual mistakes, hence the explicit commands. Confirm after deploy (task 5).
- The first `sync --delete` must exclude the files uploaded by the later steps, otherwise it deletes them; the separate include-only syncs don't use `--delete`.
- Invalidate only entry points; hashed and versioned files never need invalidation.

### 5. Verify after each deploy (`scripts/verify-deploy.sh`)
```bash
U=https://<distribution>.cloudfront.net
curl -sI -H 'Accept-Encoding: br,gzip' $U/ | grep -iE 'content-type|cache-control|content-encoding'
curl -sI $U/wasm/tfjs-backend-wasm-simd.wasm | grep -iE 'content-type'          # application/wasm
curl -sI $U/models/quick/s3/detector/group1-shard1of1.bin.gz | grep -iE 'content-type|content-encoding'  # octet-stream, no encoding
curl -sI -H 'Accept-Encoding: br' $U/models/quick/s3/detector/model.json | grep -i content-encoding     # br
curl -sI http://<distribution>.cloudfront.net/ | grep -i location                  # redirect to https
curl -sI --http3 $U/ 2>/dev/null | head -1 || echo "curl lacks http3; check alt-svc header instead"
```
Then open on the phone, check camera prompt, and run the Slow 4G ready test (file 11) against the CloudFront URL.

### 6. Deploy order
1. **Hour ~3:** Quick mode only (`models/quick/`), so the emergency demo is live early.
2. Each merge to `main` redeploys; Full mode appears when its models are merged.
3. Before the demo: freeze `main`, tag `v1.0.0`, verify (task 5), cache both modes on the demo phone.

### 7. Custom domain (optional, human decision)
Only if the team has a domain: ACM certificate in `us-east-1`, `Aliases` on the distribution, DNS record. Not needed: the `*.cloudfront.net` URL already has HTTPS.

---

## Acceptance criteria
- [ ] `infra/static-site.yaml` and `infra/github-oidc-role.yaml` pass `cfn-lint`
- [ ] Bucket is private; only CloudFront via OAC can read it
- [ ] Trust policy limited to `repo:OWNER/REPO:ref:refs/heads/main` and `aud` `sts.amazonaws.com`
- [ ] No AWS keys or secrets anywhere in the repo or GitHub secrets; only non-secret variables
- [ ] Deploy workflow green on `main`; `verify-deploy.sh` shows correct types, cache headers, br on text, no Content-Encoding on `.bin.gz`, HTTPS redirect
- [ ] Quick mode deployed and opened on the phone over HTTPS by hour ~3; camera works
- [ ] Slow 4G ready time re-measured on the CloudFront URL for each mode
- [ ] Runbook lists every command the human ran (no account IDs committed)

## Deliverables
- `infra/static-site.yaml`, `infra/github-oidc-role.yaml`
- `.github/workflows/deploy.yml`, `scripts/verify-deploy.sh`
- `docs/deploy/runbook.md`, `docs/decisions/ADR-014-hosting.md`

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| OIDC assume-role fails | check `sub` string exactly (case, branch), `permissions: id-token: write`, provider exists once |
| Old `index.html` served after deploy | invalidation step; `no-cache` header |
| Wrong MIME on wasm → slower start | explicit `--content-type application/wasm` |
| AWS account not ready in time | serve `web/dist` from any HTTPS static host temporarily, only with the team's agreement; keep the AWS work for the final deploy |
| Unexpected cost | human sets a budget alert; delete stacks after the event (`aws cloudformation delete-stack`, empty the bucket first) |

---

## Git
- **Issue title:** Deploy the static app to AWS with S3, CloudFront and GitHub OIDC
- **Labels:** `type: infra`, `area: web`, `priority: high`
- **Branch:** `ci/deploy-aws-static-site`
- **Example commits:**
  - `feat(infra): add private s3 bucket and cloudfront distribution with oac`
  - `feat(infra): add github oidc deploy role with least privilege`
  - `ci(deploy): build, size-check and sync to s3 with per-type cache headers`
  - `ci(deploy): invalidate entry points after upload`
  - `docs(deploy): add human runbook and verification script`
- **PR title:** `ci(deploy): deploy static app to s3 and cloudfront via github oidc`
- **PR checklist additions:** `cfn-lint` output, `verify-deploy.sh` output, phone screenshot over HTTPS, confirmation that no secrets were added.
