#!/usr/bin/env bash
# Download Online Retail II from the UCI repository (CC BY 4.0), check its SHA-256, convert to parquet.
set -euo pipefail
URL="https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
SHA256="${DATA_SHA256:-572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb}"
OUT="${1:-data}"
mkdir -p "$OUT"
if [ ! -f "$OUT/transactions.parquet" ]; then
  curl -fsSL --retry 3 -o "$OUT/dataset.zip" "$URL"
  echo "sha256: $(sha256sum "$OUT/dataset.zip" | cut -d' ' -f1)"
  if [ "$SHA256" != "PIN_ME" ]; then echo "$SHA256  $OUT/dataset.zip" | sha256sum -c -; fi
  unzip -o -q "$OUT/dataset.zip" -d "$OUT"
  python scripts/convert.py "$(find "$OUT" -name '*.xlsx' | head -1)" "$OUT/transactions.parquet"
  rm -f "$OUT/dataset.zip" "$OUT"/*.xlsx
fi
ls -la "$OUT"
