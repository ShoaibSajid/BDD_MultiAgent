#!/bin/bash
# Test W&B integration with a single model (1 epoch only)

echo "🧪 Testing W&B YOLO Training Integration"
echo "========================================"

# Use night_clear since dawn_dusk datasets are empty
COMBINATION="night_clear"
TIME_CATEGORY="night"
EPOCHS=1  # Just 1 epoch for testing
IMGSZ=640
BATCH_SIZE=2

# W&B Configuration
WANDB_API_KEY="82a0af04709dadde3e7046b079f2bd81cbee2698"
WANDB_PROJECT="YOLO_EXP"
WANDB_RUN_NAME="test_${COMBINATION}_$(date +%H%M%S)"

CONFIG_FILE="configs/$TIME_CATEGORY/$COMBINATION.yaml"
OUTPUT_DIR="models/$TIME_CATEGORY/${COMBINATION}_test"
LOG_DIR="logs/$TIME_CATEGORY"

echo "Test Configuration with W&B:"
echo "  Model: $COMBINATION"
echo "  Config: $CONFIG_FILE"
echo "  Output: $OUTPUT_DIR"
echo "  Epochs: $EPOCHS (testing only)"
echo "  Batch Size: $BATCH_SIZE (testing only)"
echo "  W&B Project: $WANDB_PROJECT"
echo "  W&B Run: $WANDB_RUN_NAME"
echo "  W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP"

# Verify files exist
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ Config file not found: $CONFIG_FILE"
    exit 1
fi

echo "✅ Config file found: $CONFIG_FILE"

# Check if dataset directory structure exists
# Get the path from the config file and construct the train images directory
DATASET_PATH=$(grep "^path:" "$CONFIG_FILE" | cut -d' ' -f2)
TRAIN_PATH=$(grep "^train:" "$CONFIG_FILE" | cut -d' ' -f2)
FULL_TRAIN_PATH="$DATASET_PATH/$TRAIN_PATH"

if [ ! -d "$FULL_TRAIN_PATH" ]; then
    echo "❌ Training images directory not found: $FULL_TRAIN_PATH"
    exit 1
fi

echo "✅ Training images directory found: $FULL_TRAIN_PATH"

# Count images in the training directory (including symbolic links)
IMAGE_COUNT=$(find "$FULL_TRAIN_PATH" \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) | wc -l)
echo "   Images in training set: $IMAGE_COUNT"

if [ "$IMAGE_COUNT" -eq 0 ]; then
    echo "❌ No images found in training directory!"
    echo "ℹ️  Available datasets with images:"
    echo "   - night_clear: $(find datasets/bdd100k_filtered/night_clear -name "*.jpg" | wc -l) images"
    echo "   - daytime_clear: $(find datasets/bdd100k_filtered/daytime_clear -name "*.jpg" | wc -l) images"
    echo "   - night_undefined: $(find datasets/bdd100k_filtered/night_undefined -name "*.jpg" | wc -l) images"
    exit 1
fi

# Create output directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

# Docker training command with W&B
DOCKER_CMD="docker run --rm --gpus all \
  -v /Shoaib:/Shoaib \
  -w /Shoaib/Experiment \
  -e WANDB_API_KEY='$WANDB_API_KEY' \
  -e WANDB_PROJECT='$WANDB_PROJECT' \
  -e WANDB_RUN_NAME='$WANDB_RUN_NAME' \
  -e WANDB_MODE='online' \
  -e WANDB_DIR='/Shoaib/logs' \
  -e WANDB_CONSOLE='auto' \
  --name yolo_wandb_test \
  ultralytics/ultralytics:latest \
  yolo train \
  model=yolov8n.pt \
  data=$CONFIG_FILE \
  epochs=$EPOCHS \
  imgsz=$IMGSZ \
  batch=$BATCH_SIZE \
  project=$OUTPUT_DIR \
  name=test_wandb \
  save_period=1"

echo ""
echo "🚀 Running test training with W&B..."
echo "Docker command: $DOCKER_CMD"
echo ""

eval $DOCKER_CMD 2>&1 | tee "$LOG_DIR/${COMBINATION}_wandb_test.log"

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ W&B test training completed successfully!"
    echo "📁 Check results in: $OUTPUT_DIR/test_wandb/"
    echo "📜 Log file: $LOG_DIR/${COMBINATION}_wandb_test.log"
    echo "📊 W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP/runs/$WANDB_RUN_NAME"
    echo ""
    echo "🎉 W&B integration working perfectly!"
    echo "Ready for full parallel training with all 16 models."
else
    echo ""
    echo "❌ W&B test training failed. Check the log for details."
    exit 1
fi
