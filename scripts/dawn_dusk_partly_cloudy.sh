#!/bin/bash
# Training script for dawn_dusk_partly_cloudy
# Generated automatically - modify as needed

set -e  # Exit on any error

echo "Starting training for dawn_dusk_partly_cloudy"
echo "Time category: dawn_dusk"
echo "Start time: $(date)"

# Configuration
COMBINATION="dawn_dusk_partly_cloudy"
TIME_CATEGORY="dawn_dusk"
EPOCHS=100
IMGSZ=640
BATCH_SIZE=16
EXPERIMENT_DIR="/Shoaib/Experiment"
CONFIG_FILE="$EXPERIMENT_DIR/configs/$TIME_CATEGORY/$COMBINATION.yaml"
OUTPUT_DIR="$EXPERIMENT_DIR/models/$TIME_CATEGORY/$COMBINATION"
LOG_DIR="$EXPERIMENT_DIR/logs/$TIME_CATEGORY"

# Create output directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

# Log file
LOG_FILE="$LOG_DIR/$COMBINATION.log"

echo "Configuration:"
echo "  Combination: $COMBINATION"
echo "  Epochs: $EPOCHS"
echo "  Image size: $IMGSZ"
echo "  Batch size: $BATCH_SIZE"
echo "  Config file: $CONFIG_FILE"
echo "  Output directory: $OUTPUT_DIR"
echo "  Log file: $LOG_FILE"

# YOLO training command (adjust based on your YOLO version)
# This assumes you're using YOLOv8/YOLOv5 in Docker
DOCKER_CMD="docker run --rm --gpus all \
  -v /Shoaib:/Shoaib \
  -w /Shoaib/Experiment \
  ultralytics/ultralytics:latest \
  yolo train \
  model=yolov8n.pt \
  data=$CONFIG_FILE \
  epochs=$EPOCHS \
  imgsz=$IMGSZ \
  batch=$BATCH_SIZE \
  project=$OUTPUT_DIR \
  name=training \
  save_period=10 \
  patience=20"

echo "Docker command:"
echo "$DOCKER_CMD"

# Execute training
echo "Starting training..."
eval $DOCKER_CMD 2>&1 | tee "$LOG_FILE"

# Training completion
if [ $? -eq 0 ]; then
    echo "Training completed successfully for $COMBINATION"
    echo "End time: $(date)"
    echo "Results saved to: $OUTPUT_DIR"
    echo "Logs saved to: $LOG_FILE"
else
    echo "Training failed for $COMBINATION"
    exit 1
fi
