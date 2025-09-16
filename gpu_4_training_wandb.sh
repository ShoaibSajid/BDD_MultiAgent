#!/bin/bash
# GPU 4 training script with memory optimization and meaningful W&B names
set -e

GPU_LOG_DIR="/Shoaib/logs/bdd100k_parallel_20250916_031859/gpu_logs/gpu_4"
mkdir -p "$GPU_LOG_DIR"

echo "GPU 4: Starting training with MEANINGFUL W&B NAMES ($(date))" | tee "$GPU_LOG_DIR/gpu_4_session.log"
echo "Models assigned: daytime_partly_cloudy night_undefined" | tee -a "$GPU_LOG_DIR/gpu_4_session.log"
echo "Memory limit: 16g" | tee -a "$GPU_LOG_DIR/gpu_4_session.log"
echo "Shared memory: 8g" | tee -a "$GPU_LOG_DIR/gpu_4_session.log"
echo "Max workers: 4" | tee -a "$GPU_LOG_DIR/gpu_4_session.log"
echo "W&B Integration: ENABLED with MEANINGFUL NAMES ✅" | tee -a "$GPU_LOG_DIR/gpu_4_session.log"

export CUDA_VISIBLE_DEVICES=4

# Memory monitoring function
monitor_memory() {
    while true; do
        echo "$(date): GPU 4 Memory Status:" | tee -a "$GPU_LOG_DIR/memory_monitor.log"
        nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | grep "^4," | tee -a "$GPU_LOG_DIR/memory_monitor.log"
        free -h | grep "Mem:" | tee -a "$GPU_LOG_DIR/memory_monitor.log"
        echo "---" | tee -a "$GPU_LOG_DIR/memory_monitor.log"
        sleep 300  # Every 5 minutes
    done
}

# Start memory monitoring in background
monitor_memory &
MONITOR_PID=$!

# Function to cleanup on exit
cleanup() {
    echo "GPU 4: Cleaning up..." | tee -a "$GPU_LOG_DIR/gpu_4_session.log"
    kill $MONITOR_PID 2>/dev/null || true
    docker stop $(docker ps -q --filter "name=yolo_*_gpu4_*") 2>/dev/null || true
}
trap cleanup EXIT


echo "GPU 4: Starting daytime_partly_cloudy with meaningful W&B name ($(date))" | tee -a "$GPU_LOG_DIR/gpu_4_session.log"

# Configuration for daytime_partly_cloudy
COMBINATION="daytime_partly_cloudy"
TIME_CATEGORY="daytime"
EPOCHS=100
IMGSZ=640
BATCH_SIZE=16
CONFIG_FILE="/Shoaib/Experiment/configs/$TIME_CATEGORY/daytime_partly_cloudy.yaml"
OUTPUT_DIR="/Shoaib/Experiment/models/$TIME_CATEGORY/daytime_partly_cloudy"

# Create meaningful W&B run name with key experiment info
# Format: {architecture}_{dataset}_{time}_{weather}_{size}_{batch}_{date}
# Example: yolov8n_bdd100k_night_clear_xlarge_bs8_0916
WANDB_RUN_NAME="yolov8n_bdd100k_daytime_partial_cloud_medium_bs16_$(date +%m%d)"

# Add GPU info and experiment purpose as tags
WANDB_TAGS="gpu4,weather_condition_detection,daytime,partial_cloud,medium,batch16"

# Centralized logging
MODEL_LOG_DIR="/Shoaib/logs/bdd100k_parallel_20250916_031859/model_logs/daytime_partly_cloudy"
WANDB_LOG_DIR="/Shoaib/logs/bdd100k_parallel_20250916_031859/wandb_logs/daytime_partly_cloudy"
mkdir -p "$MODEL_LOG_DIR"
mkdir -p "$WANDB_LOG_DIR"

# Local experiment logs
LOCAL_LOG_DIR="/Shoaib/Experiment/logs/$TIME_CATEGORY"
mkdir -p "$LOCAL_LOG_DIR"
mkdir -p "$OUTPUT_DIR"

# Log files
MAIN_LOG_FILE="$MODEL_LOG_DIR/daytime_partly_cloudy_training.log"
LOCAL_LOG_FILE="$LOCAL_LOG_DIR/daytime_partly_cloudy.log"

echo "GPU 4 - daytime_partly_cloudy: Configuration with MEANINGFUL W&B NAMING:" | tee "$MAIN_LOG_FILE"
echo "  Config file: $CONFIG_FILE" | tee -a "$MAIN_LOG_FILE"
echo "  Batch size: 16 (optimized for medium dataset)" | tee -a "$MAIN_LOG_FILE"
echo "  Workers: 4" | tee -a "$MAIN_LOG_FILE"
echo "  Memory limit: 16g" | tee -a "$MAIN_LOG_FILE"
echo "  Shared memory: 8g" | tee -a "$MAIN_LOG_FILE"
echo "  Dataset: daytime partial_cloud conditions (23074 images)" | tee -a "$MAIN_LOG_FILE"
echo "  W&B Project: YOLO_EXP" | tee -a "$MAIN_LOG_FILE"
echo "  W&B Run Name: $WANDB_RUN_NAME" | tee -a "$MAIN_LOG_FILE"
echo "  W&B Tags: $WANDB_TAGS" | tee -a "$MAIN_LOG_FILE"

# Verify config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: $CONFIG_FILE" | tee -a "$MAIN_LOG_FILE"
    exit 1
fi

# Check if dataset has actual images
DATASET_PATH=$(grep "^path:" "$CONFIG_FILE" | cut -d' ' -f2)
TRAIN_PATH=$(grep "^train:" "$CONFIG_FILE" | cut -d' ' -f2)
FULL_TRAIN_PATH="$DATASET_PATH/$TRAIN_PATH"
IMAGE_COUNT=$(find "$FULL_TRAIN_PATH" \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) | wc -l)

if [ "$IMAGE_COUNT" -eq 0 ]; then
    echo "ERROR: No images found in $FULL_TRAIN_PATH" | tee -a "$MAIN_LOG_FILE"
    exit 1
fi

echo "Verified: $IMAGE_COUNT images found in dataset" | tee -a "$MAIN_LOG_FILE"

# Docker training command with meaningful W&B naming and tags
DOCKER_CMD="docker run --rm --gpus device=4 \
  --memory=16g \
  --shm-size=8g \
  --cpus=8 \
  -v /Shoaib:/Shoaib \
  -w /Shoaib/Experiment \
  -e WANDB_API_KEY='82a0af04709dadde3e7046b079f2bd81cbee2698' \
  -e WANDB_PROJECT='YOLO_EXP' \
  -e WANDB_RUN_NAME='$WANDB_RUN_NAME' \
  -e WANDB_TAGS='$WANDB_TAGS' \
  -e WANDB_MODE='online' \
  -e WANDB_DIR='/Shoaib/logs' \
  -e WANDB_CONSOLE='auto' \
  -e WANDB_SILENT='false' \
  --name yolo_daytime_partly_cloudy_gpu4_wandb \
  ultralytics/ultralytics:latest \
  sh -c 'yolo settings wandb=True > /dev/null && yolo train \
  model=yolov8n.pt \
  data=$CONFIG_FILE \
  epochs=$EPOCHS \
  imgsz=$IMGSZ \
  batch=$BATCH_SIZE \
  workers=4 \
  project=$OUTPUT_DIR \
  name=training \
  save_period=10 \
  patience=20 \
  device=0 \
  cache=False \
  amp=True'"

echo "GPU 4 - daytime_partly_cloudy: Starting training with meaningful W&B naming..." | tee -a "$MAIN_LOG_FILE"
echo "🏷️ W&B Run: $WANDB_RUN_NAME" | tee -a "$MAIN_LOG_FILE"
echo "🏷️ W&B Tags: $WANDB_TAGS" | tee -a "$MAIN_LOG_FILE"

# Pre-training memory check
echo "Pre-training memory status:" | tee -a "$MAIN_LOG_FILE"
free -h | tee -a "$MAIN_LOG_FILE"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | grep "^4," | tee -a "$MAIN_LOG_FILE"

echo "🚀 Starting daytime partial_cloud condition training with W&B..." | tee -a "$MAIN_LOG_FILE"
echo "📊 W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP" | tee -a "$MAIN_LOG_FILE"

# Run training with comprehensive logging and meaningful W&B names
eval $DOCKER_CMD 2>&1 | tee "$MAIN_LOG_FILE" "$LOCAL_LOG_FILE"

# Check training status
TRAIN_STATUS=${PIPESTATUS[0]}
if [ $TRAIN_STATUS -eq 0 ]; then
    echo "GPU 4 - daytime_partly_cloudy: ✅ Training completed successfully with meaningful W&B naming ($(date))" | tee -a "$MAIN_LOG_FILE" -a "$GPU_LOG_DIR/gpu_4_session.log"
    
    # Copy results to centralized logs
    if [ -d "$OUTPUT_DIR/training" ]; then
        cp -r "$OUTPUT_DIR/training"/* "$MODEL_LOG_DIR/" 2>/dev/null || true
    fi
    
    echo "📊 W&B Run: https://wandb.ai/shoaib/YOLO_EXP/runs/$WANDB_RUN_NAME" | tee -a "$MAIN_LOG_FILE"
    echo "🏷️ Search by tags: daytime, partial_cloud, medium, batch16" | tee -a "$MAIN_LOG_FILE"
else
    echo "GPU 4 - daytime_partly_cloudy: ❌ Training failed with exit code $TRAIN_STATUS ($(date))" | tee -a "$MAIN_LOG_FILE" -a "$GPU_LOG_DIR/gpu_4_session.log"
    
    # Log error details
    echo "Error logs:" | tee -a "$MAIN_LOG_FILE"
    docker logs yolo_daytime_partly_cloudy_gpu4_wandb 2>&1 | tail -50 | tee -a "$MAIN_LOG_FILE" || true
fi

# Post-training memory status
echo "Post-training memory status:" | tee -a "$MAIN_LOG_FILE"
free -h | tee -a "$MAIN_LOG_FILE"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | grep "^4," | tee -a "$MAIN_LOG_FILE"

# Force cleanup of Docker resources
docker stop yolo_daytime_partly_cloudy_gpu4_wandb 2>/dev/null || true
docker system prune -f 2>/dev/null || true

# Small delay between models on same GPU to prevent resource conflicts
sleep 10


echo "GPU 4: Starting night_undefined with meaningful W&B name ($(date))" | tee -a "$GPU_LOG_DIR/gpu_4_session.log"

# Configuration for night_undefined
COMBINATION="night_undefined"
TIME_CATEGORY="night"
EPOCHS=100
IMGSZ=640
BATCH_SIZE=24
CONFIG_FILE="/Shoaib/Experiment/configs/$TIME_CATEGORY/night_undefined.yaml"
OUTPUT_DIR="/Shoaib/Experiment/models/$TIME_CATEGORY/night_undefined"

# Create meaningful W&B run name with key experiment info
# Format: {architecture}_{dataset}_{time}_{weather}_{size}_{batch}_{date}
# Example: yolov8n_bdd100k_night_clear_xlarge_bs8_0916
WANDB_RUN_NAME="yolov8n_bdd100k_night_mixed_xsmall_bs24_$(date +%m%d)"

# Add GPU info and experiment purpose as tags
WANDB_TAGS="gpu4,weather_condition_detection,night,mixed,xsmall,batch24"

# Centralized logging
MODEL_LOG_DIR="/Shoaib/logs/bdd100k_parallel_20250916_031859/model_logs/night_undefined"
WANDB_LOG_DIR="/Shoaib/logs/bdd100k_parallel_20250916_031859/wandb_logs/night_undefined"
mkdir -p "$MODEL_LOG_DIR"
mkdir -p "$WANDB_LOG_DIR"

# Local experiment logs
LOCAL_LOG_DIR="/Shoaib/Experiment/logs/$TIME_CATEGORY"
mkdir -p "$LOCAL_LOG_DIR"
mkdir -p "$OUTPUT_DIR"

# Log files
MAIN_LOG_FILE="$MODEL_LOG_DIR/night_undefined_training.log"
LOCAL_LOG_FILE="$LOCAL_LOG_DIR/night_undefined.log"

echo "GPU 4 - night_undefined: Configuration with MEANINGFUL W&B NAMING:" | tee "$MAIN_LOG_FILE"
echo "  Config file: $CONFIG_FILE" | tee -a "$MAIN_LOG_FILE"
echo "  Batch size: 24 (optimized for xsmall dataset)" | tee -a "$MAIN_LOG_FILE"
echo "  Workers: 4" | tee -a "$MAIN_LOG_FILE"
echo "  Memory limit: 16g" | tee -a "$MAIN_LOG_FILE"
echo "  Shared memory: 8g" | tee -a "$MAIN_LOG_FILE"
echo "  Dataset: night mixed conditions (1621 images)" | tee -a "$MAIN_LOG_FILE"
echo "  W&B Project: YOLO_EXP" | tee -a "$MAIN_LOG_FILE"
echo "  W&B Run Name: $WANDB_RUN_NAME" | tee -a "$MAIN_LOG_FILE"
echo "  W&B Tags: $WANDB_TAGS" | tee -a "$MAIN_LOG_FILE"

# Verify config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: $CONFIG_FILE" | tee -a "$MAIN_LOG_FILE"
    exit 1
fi

# Check if dataset has actual images
DATASET_PATH=$(grep "^path:" "$CONFIG_FILE" | cut -d' ' -f2)
TRAIN_PATH=$(grep "^train:" "$CONFIG_FILE" | cut -d' ' -f2)
FULL_TRAIN_PATH="$DATASET_PATH/$TRAIN_PATH"
IMAGE_COUNT=$(find "$FULL_TRAIN_PATH" \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) | wc -l)

if [ "$IMAGE_COUNT" -eq 0 ]; then
    echo "ERROR: No images found in $FULL_TRAIN_PATH" | tee -a "$MAIN_LOG_FILE"
    exit 1
fi

echo "Verified: $IMAGE_COUNT images found in dataset" | tee -a "$MAIN_LOG_FILE"

# Docker training command with meaningful W&B naming and tags
DOCKER_CMD="docker run --rm --gpus device=4 \
  --memory=16g \
  --shm-size=8g \
  --cpus=8 \
  -v /Shoaib:/Shoaib \
  -w /Shoaib/Experiment \
  -e WANDB_API_KEY='82a0af04709dadde3e7046b079f2bd81cbee2698' \
  -e WANDB_PROJECT='YOLO_EXP' \
  -e WANDB_RUN_NAME='$WANDB_RUN_NAME' \
  -e WANDB_TAGS='$WANDB_TAGS' \
  -e WANDB_MODE='online' \
  -e WANDB_DIR='/Shoaib/logs' \
  -e WANDB_CONSOLE='auto' \
  -e WANDB_SILENT='false' \
  --name yolo_night_undefined_gpu4_wandb \
  ultralytics/ultralytics:latest \
  sh -c 'yolo settings wandb=True > /dev/null && yolo train \
  model=yolov8n.pt \
  data=$CONFIG_FILE \
  epochs=$EPOCHS \
  imgsz=$IMGSZ \
  batch=$BATCH_SIZE \
  workers=4 \
  project=$OUTPUT_DIR \
  name=training \
  save_period=10 \
  patience=20 \
  device=0 \
  cache=False \
  amp=True'"

echo "GPU 4 - night_undefined: Starting training with meaningful W&B naming..." | tee -a "$MAIN_LOG_FILE"
echo "🏷️ W&B Run: $WANDB_RUN_NAME" | tee -a "$MAIN_LOG_FILE"
echo "🏷️ W&B Tags: $WANDB_TAGS" | tee -a "$MAIN_LOG_FILE"

# Pre-training memory check
echo "Pre-training memory status:" | tee -a "$MAIN_LOG_FILE"
free -h | tee -a "$MAIN_LOG_FILE"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | grep "^4," | tee -a "$MAIN_LOG_FILE"

echo "🚀 Starting night mixed condition training with W&B..." | tee -a "$MAIN_LOG_FILE"
echo "📊 W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP" | tee -a "$MAIN_LOG_FILE"

# Run training with comprehensive logging and meaningful W&B names
eval $DOCKER_CMD 2>&1 | tee "$MAIN_LOG_FILE" "$LOCAL_LOG_FILE"

# Check training status
TRAIN_STATUS=${PIPESTATUS[0]}
if [ $TRAIN_STATUS -eq 0 ]; then
    echo "GPU 4 - night_undefined: ✅ Training completed successfully with meaningful W&B naming ($(date))" | tee -a "$MAIN_LOG_FILE" -a "$GPU_LOG_DIR/gpu_4_session.log"
    
    # Copy results to centralized logs
    if [ -d "$OUTPUT_DIR/training" ]; then
        cp -r "$OUTPUT_DIR/training"/* "$MODEL_LOG_DIR/" 2>/dev/null || true
    fi
    
    echo "📊 W&B Run: https://wandb.ai/shoaib/YOLO_EXP/runs/$WANDB_RUN_NAME" | tee -a "$MAIN_LOG_FILE"
    echo "🏷️ Search by tags: night, mixed, xsmall, batch24" | tee -a "$MAIN_LOG_FILE"
else
    echo "GPU 4 - night_undefined: ❌ Training failed with exit code $TRAIN_STATUS ($(date))" | tee -a "$MAIN_LOG_FILE" -a "$GPU_LOG_DIR/gpu_4_session.log"
    
    # Log error details
    echo "Error logs:" | tee -a "$MAIN_LOG_FILE"
    docker logs yolo_night_undefined_gpu4_wandb 2>&1 | tail -50 | tee -a "$MAIN_LOG_FILE" || true
fi

# Post-training memory status
echo "Post-training memory status:" | tee -a "$MAIN_LOG_FILE"
free -h | tee -a "$MAIN_LOG_FILE"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | grep "^4," | tee -a "$MAIN_LOG_FILE"

# Force cleanup of Docker resources
docker stop yolo_night_undefined_gpu4_wandb 2>/dev/null || true
docker system prune -f 2>/dev/null || true

# Small delay between models on same GPU to prevent resource conflicts
sleep 10


echo "GPU 4: All assigned models completed with meaningful W&B names ($(date))" | tee -a "$GPU_LOG_DIR/gpu_4_session.log"

# Final cleanup
cleanup
