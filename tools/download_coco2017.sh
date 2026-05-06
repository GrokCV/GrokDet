#!/usr/bin/env bash
set -euo pipefail

SAVE_DIR="${1:-data/coco}"
THREADS="${THREADS:-16}"

mkdir -p "$SAVE_DIR"
cd "$SAVE_DIR"

download() {
    local url="$1"
    local out="$2"

    if [ -f "$out" ]; then
        echo "$out already exists, skip download."
    else
        echo "Downloading $out ..."
        aria2c \
            -x "$THREADS" \
            -s "$THREADS" \
            -k 1M \
            -c \
            --auto-file-renaming=false \
            -o "$out" \
            "$url"
    fi
}

download "http://images.cocodataset.org/zips/train2017.zip" "train2017.zip"
download "http://images.cocodataset.org/zips/val2017.zip" "val2017.zip"
download "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" "annotations_trainval2017.zip"

[ -d train2017 ] || unzip -q train2017.zip
[ -d val2017 ] || unzip -q val2017.zip
[ -d annotations ] || unzip -q annotations_trainval2017.zip

echo "Finished."
echo "Dataset root: $SAVE_DIR"