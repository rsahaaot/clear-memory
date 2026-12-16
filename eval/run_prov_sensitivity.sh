#!/bin/bash
# RQ1: CLEAR revocation under oracle, automatic and corrupted provenance (LoCoMo test split).
set -e
cd "$(dirname "$0")/.."
for m in oracle nli top1 session thresh missing0.1 missing0.4 wrong0.1 wrong0.4; do
  if [ -f runs/provsens/$m/manifest.json ]; then continue; fi
  if [ "$m" = "oracle" ]; then PM=""; else PM="--prov-map runs/provenance/$m.json"; fi
  python3 -m eval.run_revocation --out provsens/$m --variants P --turn-events 10 --retained 20 --digests --alias 0.85 --tmp /tmp/provsens $PM
done
