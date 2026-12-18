#!/usr/bin/env bash
# Download the LOFAR RFI dataset (Mesarcik et al. 2022, CC BY 4.0) from Zenodo record 6724065.
#
#   training/download_dataset.sh [target-dir]     # default: data/
#
# Fetches LOFAR_Full_RFI_dataset.pkl (~10 GB), resumes interrupted downloads,
# verifies the MD5 checksum published by Zenodo and links it as data/dataset.pkl.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR="${1:-data}"
RECORD=6724065
FILE=LOFAR_Full_RFI_dataset.pkl
mkdir -p "$DIR"

echo "Querying Zenodo record $RECORD ..."
META=$(curl -fsSL "https://zenodo.org/api/records/$RECORD")
read -r URL MD5 SIZE < <(python3 -c '
import json, sys
d = json.loads(sys.argv[1])
for f in d["files"]:
    if f["key"] == sys.argv[2]:
        print(f["links"]["self"], f["checksum"].split(":", 1)[1], f["size"])
        break
else:
    sys.exit("file not found in record")
' "$META" "$FILE")
echo "$FILE: $((SIZE / 1000000)) MB, md5 $MD5"

DEST="$DIR/$FILE"
if [[ -f "$DEST" && $(stat -c %s "$DEST") == "$SIZE" ]]; then
  echo "already downloaded"
else
  FREE=$(df --output=avail -B1 "$DIR" | tail -1)
  if (( FREE < SIZE )); then echo "not enough disk space in $DIR" >&2; exit 1; fi
  curl -fL --retry 5 --retry-delay 10 -C - -o "$DEST" "$URL"
fi

echo "Verifying checksum (takes a minute)..."
echo "$MD5  $DEST" | md5sum -c -
ln -sf "$FILE" "$DIR/dataset.pkl"
echo "OK: $DIR/dataset.pkl"
