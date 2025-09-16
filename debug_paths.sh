#!/bin/bash

CONFIG_FILE="configs/night/night_clear.yaml"

echo "Config file contents:"
cat "$CONFIG_FILE"
echo ""

DATASET_PATH=$(grep "^path:" "$CONFIG_FILE" | cut -d' ' -f2)
TRAIN_PATH=$(grep "^train:" "$CONFIG_FILE" | cut -d' ' -f2)
FULL_TRAIN_PATH="$DATASET_PATH/$TRAIN_PATH"

echo "DATASET_PATH: '$DATASET_PATH'"
echo "TRAIN_PATH: '$TRAIN_PATH'"
echo "FULL_TRAIN_PATH: '$FULL_TRAIN_PATH'"

echo ""
echo "Does FULL_TRAIN_PATH exist as directory?"
if [ -d "$FULL_TRAIN_PATH" ]; then
    echo "✅ Yes, directory exists"
else
    echo "❌ No, directory does not exist"
fi

echo ""
echo "Image count in directory:"
IMAGE_COUNT=$(find "$FULL_TRAIN_PATH" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | wc -l)
echo "Count: $IMAGE_COUNT"

echo ""
echo "First few files in directory:"
find "$FULL_TRAIN_PATH" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | head -5
