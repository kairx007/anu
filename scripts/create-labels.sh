#!/usr/bin/env bash
set -euo pipefail
while IFS='|' read -r name color desc; do
  gh label create "$name" --color "$color" --description "$desc" --force
done <<'EOF'
type: feature|1D76DB|New capability
type: bug|D73A4A|Something broken
type: perf|FBCA04|Speed, size or load time
type: docs|0075CA|Documentation
type: infra|5319E7|CI, cloud, deployment
area: data|C2E0C6|Datasets and labels
area: models|BFD4F2|Training, export, quantisation
area: eval|D4C5F9|Evaluation and results
area: web|F9D0C4|Browser engine and UI
area: demo|FEF2C0|Demo and judging material
priority: high|B60205|On the critical path
blocked|000000|Waiting on something outside the repo
EOF
