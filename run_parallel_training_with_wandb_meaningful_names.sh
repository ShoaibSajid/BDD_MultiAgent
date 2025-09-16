#!/bin/bash
# Optimized Parallel training orchestrator with W&B and meaningful run names
# Distributes 10 models (with actual data) across 5 RTX 3090 GPUs with optimized resource usage

set -e

EXPERIMENT_DIR="/Shoaib/Experiment"
CENTRAL_LOG_DIR="/Shoaib/logs"
NUM_GPUS=5

# W&B Configuration
WANDB_API_KEY="82a0af04709dadde3e7046b079f2bd81cbee2698"
WANDB_PROJECT="YOLO_EXP"

# Memory and Resource Limits
MAX_WORKERS=4                # Reduced workers to prevent memory issues
SHARED_MEMORY_SIZE="8g"      # 8GB shared memory per container
MEMORY_LIMIT="16g"           # 16GB RAM limit per container
STAGGER_DELAY=30             # 30 seconds between GPU startups

# Experiment metadata for meaningful names
MODEL_ARCH="yolov8n"         # Model architecture
DATASET_NAME="bdd100k"       # Dataset name
EXPERIMENT_PURPOSE="weather_condition_detection"  # Experiment purpose

# Create timestamped experiment session
EXPERIMENT_SESSION="bdd100k_parallel_$(date +%Y%m%d_%H%M%S)"
SESSION_LOG_DIR="$CENTRAL_LOG_DIR/$EXPERIMENT_SESSION"

# Create logging directory structure
mkdir -p "$SESSION_LOG_DIR"/{session,gpu_logs,model_logs,monitoring,results,wandb_logs}

echo "==================================================="
echo "BDD100k YOLO Parallel Training - Meaningful W&B Names"
echo "GPUs Available: $NUM_GPUS (RTX 3090 - 24GB VRAM each)"
echo "Models to Train: 10 (only models with actual data)"
echo "Session ID: $EXPERIMENT_SESSION"
echo "W&B Project: $WANDB_PROJECT"
echo "Central Logs: $SESSION_LOG_DIR"
echo "Memory Limit per Container: $MEMORY_LIMIT"
echo "Shared Memory per Container: $SHARED_MEMORY_SIZE"
echo "W&B Integration: ENABLED with MEANINGFUL NAMES ✅"
echo "Start time: $(date)"
echo "==================================================" | tee "$SESSION_LOG_DIR/session/main.log"

# Define models with actual data and their approximate dataset sizes (for load balancing)
declare -A MODEL_SIZES=(
    ["night_clear"]=107439
    ["daytime_clear"]=62240
    ["daytime_overcast"]=38836
    ["daytime_undefined"]=29224
    ["daytime_partly_cloudy"]=23074
    ["daytime_snowy"]=10115
    ["night_rainy"]=10121
    ["daytime_rainy"]=8384
    ["night_snowy"]=6574
    ["night_undefined"]=1621
)

# Map models to their time categories
declare -A TIME_CATEGORIES=(
    ["night_clear"]="night"
    ["night_rainy"]="night"
    ["night_snowy"]="night"
    ["night_undefined"]="night"
    ["daytime_clear"]="daytime"
    ["daytime_overcast"]="daytime"
    ["daytime_undefined"]="daytime"
    ["daytime_partly_cloudy"]="daytime"
    ["daytime_snowy"]="daytime"
    ["daytime_rainy"]="daytime"
)

# Batch size optimization based on dataset size
declare -A BATCH_SIZES=(
    ["night_clear"]=8         # Large dataset, smaller batch
    ["daytime_clear"]=8       # Large dataset, smaller batch
    ["daytime_overcast"]=12   # Medium dataset
    ["daytime_undefined"]=12  # Medium dataset
    ["daytime_partly_cloudy"]=16  # Standard batch
    ["daytime_snowy"]=16      # Standard batch
    ["night_rainy"]=16        # Standard batch
    ["daytime_rainy"]=16      # Standard batch
    ["night_snowy"]=16        # Standard batch
    ["night_undefined"]=24    # Small dataset, larger batch
)

# Extract weather conditions from model names for meaningful naming
declare -A WEATHER_CONDITIONS=(
    ["night_clear"]="clear"
    ["night_rainy"]="rain"
    ["night_snowy"]="snow"
    ["night_undefined"]="mixed"
    ["daytime_clear"]="clear"
    ["daytime_overcast"]="overcast"
    ["daytime_undefined"]="mixed"
    ["daytime_partly_cloudy"]="partial_cloud"
    ["daytime_snowy"]="snow"
    ["daytime_rainy"]="rain"
)

# Dataset size categories for naming
declare -A SIZE_CATEGORIES=(
    ["night_clear"]="xlarge"     # >100k
    ["daytime_clear"]="large"    # 50-100k
    ["daytime_overcast"]="large" # 30-50k
    ["daytime_undefined"]="medium" # 20-30k
    ["daytime_partly_cloudy"]="medium" # 20-30k
    ["daytime_snowy"]="small"    # 10-20k
    ["night_rainy"]="small"      # 10-20k
    ["daytime_rainy"]="small"    # 5-10k
    ["night_snowy"]="small"      # 5-10k
    ["night_undefined"]="xsmall" # <5k
)

# Sort models by size (largest first for better load balancing)
SORTED_MODELS=(night_clear daytime_clear daytime_overcast daytime_undefined 
               daytime_partly_cloudy daytime_snowy night_rainy daytime_rainy 
               night_snowy night_undefined)

echo "Models with meaningful W&B naming (sorted by dataset size):" | tee -a "$SESSION_LOG_DIR/session/main.log"
for model in "${SORTED_MODELS[@]}"; do
    batch_size="${BATCH_SIZES[$model]}"
    time_period="${TIME_CATEGORIES[$model]}"
    weather="${WEATHER_CONDITIONS[$model]}"
    size_cat="${SIZE_CATEGORIES[$model]}"
    
    # Preview the W&B run name that will be generated
    wandb_name="${MODEL_ARCH}_${DATASET_NAME}_${time_period}_${weather}_${size_cat}_bs${batch_size}_$(date +%m%d)"
    
    printf "  %-25s: %6d images (batch_size: %2d) → W&B: %s\\n" "$model" "${MODEL_SIZES[$model]}" "$batch_size" "$wandb_name" | tee -a "$SESSION_LOG_DIR/session/main.log"
done

# Distribute models across GPUs using round-robin for better load balancing
declare -a GPU_0_MODELS=()
declare -a GPU_1_MODELS=()
declare -a GPU_2_MODELS=()
declare -a GPU_3_MODELS=()
declare -a GPU_4_MODELS=()

for i in "${!SORTED_MODELS[@]}"; do
    gpu_id=$((i % NUM_GPUS))
    case $gpu_id in
        0) GPU_0_MODELS+=("${SORTED_MODELS[$i]}") ;;
        1) GPU_1_MODELS+=("${SORTED_MODELS[$i]}") ;;
        2) GPU_2_MODELS+=("${SORTED_MODELS[$i]}") ;;
        3) GPU_3_MODELS+=("${SORTED_MODELS[$i]}") ;;
        4) GPU_4_MODELS+=("${SORTED_MODELS[$i]}") ;;
    esac
done

echo "" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "Optimized GPU Assignment:" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 0: ${GPU_0_MODELS[*]}" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 1: ${GPU_1_MODELS[*]}" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 2: ${GPU_2_MODELS[*]}" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 3: ${GPU_3_MODELS[*]}" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 4: ${GPU_4_MODELS[*]}" | tee -a "$SESSION_LOG_DIR/session/main.log"

# Function to create GPU-specific training script with memory optimizations and meaningful W&B names
create_gpu_script() {
    local gpu_id=$1
    shift
    local models=("$@")
    
    local gpu_script="$EXPERIMENT_DIR/gpu_${gpu_id}_training_wandb.sh"
    
    cat > "$gpu_script" << EOF_INNER
#!/bin/bash
# GPU $gpu_id training script with memory optimization and meaningful W&B names
set -e

GPU_LOG_DIR="$SESSION_LOG_DIR/gpu_logs/gpu_${gpu_id}"
mkdir -p "\$GPU_LOG_DIR"

echo "GPU $gpu_id: Starting training with MEANINGFUL W&B NAMES (\$(date))" | tee "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"
echo "Models assigned: ${models[*]}" | tee -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"
echo "Memory limit: $MEMORY_LIMIT" | tee -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"
echo "Shared memory: $SHARED_MEMORY_SIZE" | tee -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"
echo "Max workers: $MAX_WORKERS" | tee -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"
echo "W&B Integration: ENABLED with MEANINGFUL NAMES ✅" | tee -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"

export CUDA_VISIBLE_DEVICES=$gpu_id

# Memory monitoring function
monitor_memory() {
    while true; do
        echo "\$(date): GPU $gpu_id Memory Status:" | tee -a "\$GPU_LOG_DIR/memory_monitor.log"
        nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | grep "^$gpu_id," | tee -a "\$GPU_LOG_DIR/memory_monitor.log"
        free -h | grep "Mem:" | tee -a "\$GPU_LOG_DIR/memory_monitor.log"
        echo "---" | tee -a "\$GPU_LOG_DIR/memory_monitor.log"
        sleep 300  # Every 5 minutes
    done
}

# Start memory monitoring in background
monitor_memory &
MONITOR_PID=\$!

# Function to cleanup on exit
cleanup() {
    echo "GPU $gpu_id: Cleaning up..." | tee -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"
    kill \$MONITOR_PID 2>/dev/null || true
    docker stop \$(docker ps -q --filter "name=yolo_*_gpu${gpu_id}_*") 2>/dev/null || true
}
trap cleanup EXIT

EOF_INNER

    for model in "${models[@]}"; do
        local time_category="${TIME_CATEGORIES[$model]}"
        local batch_size="${BATCH_SIZES[$model]}"
        local weather="${WEATHER_CONDITIONS[$model]}"
        local size_cat="${SIZE_CATEGORIES[$model]}"
        local time_period="${TIME_CATEGORIES[$model]}"
        
        cat >> "$gpu_script" << EOF_INNER

echo "GPU $gpu_id: Starting $model with meaningful W&B name (\$(date))" | tee -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"

# Configuration for $model
COMBINATION="$model"
TIME_CATEGORY="$time_category"
EPOCHS=100
IMGSZ=640
BATCH_SIZE=$batch_size
CONFIG_FILE="$EXPERIMENT_DIR/configs/\$TIME_CATEGORY/$model.yaml"
OUTPUT_DIR="$EXPERIMENT_DIR/models/\$TIME_CATEGORY/$model"

# Create meaningful W&B run name with key experiment info
# Format: {architecture}_{dataset}_{time}_{weather}_{size}_{batch}_{date}
# Example: yolov8n_bdd100k_night_clear_xlarge_bs8_0916
WANDB_RUN_NAME="${MODEL_ARCH}_${DATASET_NAME}_${time_period}_${weather}_${size_cat}_bs${batch_size}_\$(date +%m%d)"

# Add GPU info and experiment purpose as tags
WANDB_TAGS="gpu${gpu_id},${EXPERIMENT_PURPOSE},${time_period},${weather},${size_cat},batch${batch_size}"

# Centralized logging
MODEL_LOG_DIR="$SESSION_LOG_DIR/model_logs/$model"
WANDB_LOG_DIR="$SESSION_LOG_DIR/wandb_logs/$model"
mkdir -p "\$MODEL_LOG_DIR"
mkdir -p "\$WANDB_LOG_DIR"

# Local experiment logs
LOCAL_LOG_DIR="$EXPERIMENT_DIR/logs/\$TIME_CATEGORY"
mkdir -p "\$LOCAL_LOG_DIR"
mkdir -p "\$OUTPUT_DIR"

# Log files
MAIN_LOG_FILE="\$MODEL_LOG_DIR/${model}_training.log"
LOCAL_LOG_FILE="\$LOCAL_LOG_DIR/$model.log"

echo "GPU $gpu_id - $model: Configuration with MEANINGFUL W&B NAMING:" | tee "\$MAIN_LOG_FILE"
echo "  Config file: \$CONFIG_FILE" | tee -a "\$MAIN_LOG_FILE"
echo "  Batch size: $batch_size (optimized for ${size_cat} dataset)" | tee -a "\$MAIN_LOG_FILE"
echo "  Workers: $MAX_WORKERS" | tee -a "\$MAIN_LOG_FILE"
echo "  Memory limit: $MEMORY_LIMIT" | tee -a "\$MAIN_LOG_FILE"
echo "  Shared memory: $SHARED_MEMORY_SIZE" | tee -a "\$MAIN_LOG_FILE"
echo "  Dataset: ${time_period} ${weather} conditions (${MODEL_SIZES[$model]} images)" | tee -a "\$MAIN_LOG_FILE"
echo "  W&B Project: $WANDB_PROJECT" | tee -a "\$MAIN_LOG_FILE"
echo "  W&B Run Name: \$WANDB_RUN_NAME" | tee -a "\$MAIN_LOG_FILE"
echo "  W&B Tags: \$WANDB_TAGS" | tee -a "\$MAIN_LOG_FILE"

# Verify config file exists
if [ ! -f "\$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: \$CONFIG_FILE" | tee -a "\$MAIN_LOG_FILE"
    exit 1
fi

# Check if dataset has actual images
DATASET_PATH=\$(grep "^path:" "\$CONFIG_FILE" | cut -d' ' -f2)
TRAIN_PATH=\$(grep "^train:" "\$CONFIG_FILE" | cut -d' ' -f2)
FULL_TRAIN_PATH="\$DATASET_PATH/\$TRAIN_PATH"
IMAGE_COUNT=\$(find "\$FULL_TRAIN_PATH" \\( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \\) | wc -l)

if [ "\$IMAGE_COUNT" -eq 0 ]; then
    echo "ERROR: No images found in \$FULL_TRAIN_PATH" | tee -a "\$MAIN_LOG_FILE"
    exit 1
fi

echo "Verified: \$IMAGE_COUNT images found in dataset" | tee -a "\$MAIN_LOG_FILE"

# Docker training command with meaningful W&B naming and tags
DOCKER_CMD="docker run --rm --gpus device=$gpu_id \\
  --memory=$MEMORY_LIMIT \\
  --shm-size=$SHARED_MEMORY_SIZE \\
  --cpus=8 \\
  -v /Shoaib:/Shoaib \\
  -w /Shoaib/Experiment \\
  -e WANDB_API_KEY='$WANDB_API_KEY' \\
  -e WANDB_PROJECT='$WANDB_PROJECT' \\
  -e WANDB_RUN_NAME='\$WANDB_RUN_NAME' \\
  -e WANDB_TAGS='\$WANDB_TAGS' \\
  -e WANDB_MODE='online' \\
  -e WANDB_DIR='/Shoaib/logs' \\
  -e WANDB_CONSOLE='auto' \\
  -e WANDB_SILENT='false' \\
  --name yolo_${model}_gpu${gpu_id}_wandb \\
  ultralytics/ultralytics:latest \\
  sh -c 'yolo settings wandb=True > /dev/null && yolo train \\
  model=${MODEL_ARCH}.pt \\
  data=\$CONFIG_FILE \\
  epochs=\$EPOCHS \\
  imgsz=\$IMGSZ \\
  batch=\$BATCH_SIZE \\
  workers=$MAX_WORKERS \\
  project=\$OUTPUT_DIR \\
  name=training \\
  save_period=10 \\
  patience=20 \\
  device=0 \\
  cache=False \\
  amp=True'"

echo "GPU $gpu_id - $model: Starting training with meaningful W&B naming..." | tee -a "\$MAIN_LOG_FILE"
echo "🏷️ W&B Run: \$WANDB_RUN_NAME" | tee -a "\$MAIN_LOG_FILE"
echo "🏷️ W&B Tags: \$WANDB_TAGS" | tee -a "\$MAIN_LOG_FILE"

# Pre-training memory check
echo "Pre-training memory status:" | tee -a "\$MAIN_LOG_FILE"
free -h | tee -a "\$MAIN_LOG_FILE"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | grep "^$gpu_id," | tee -a "\$MAIN_LOG_FILE"

echo "🚀 Starting ${time_period} ${weather} condition training with W&B..." | tee -a "\$MAIN_LOG_FILE"
echo "📊 W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP" | tee -a "\$MAIN_LOG_FILE"

# Run training with comprehensive logging and meaningful W&B names
eval \$DOCKER_CMD 2>&1 | tee "\$MAIN_LOG_FILE" "\$LOCAL_LOG_FILE"

# Check training status
TRAIN_STATUS=\${PIPESTATUS[0]}
if [ \$TRAIN_STATUS -eq 0 ]; then
    echo "GPU $gpu_id - $model: ✅ Training completed successfully with meaningful W&B naming (\$(date))" | tee -a "\$MAIN_LOG_FILE" -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"
    
    # Copy results to centralized logs
    if [ -d "\$OUTPUT_DIR/training" ]; then
        cp -r "\$OUTPUT_DIR/training"/* "\$MODEL_LOG_DIR/" 2>/dev/null || true
    fi
    
    echo "📊 W&B Run: https://wandb.ai/shoaib/YOLO_EXP/runs/\$WANDB_RUN_NAME" | tee -a "\$MAIN_LOG_FILE"
    echo "🏷️ Search by tags: ${time_period}, ${weather}, ${size_cat}, batch${batch_size}" | tee -a "\$MAIN_LOG_FILE"
else
    echo "GPU $gpu_id - $model: ❌ Training failed with exit code \$TRAIN_STATUS (\$(date))" | tee -a "\$MAIN_LOG_FILE" -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"
    
    # Log error details
    echo "Error logs:" | tee -a "\$MAIN_LOG_FILE"
    docker logs yolo_${model}_gpu${gpu_id}_wandb 2>&1 | tail -50 | tee -a "\$MAIN_LOG_FILE" || true
fi

# Post-training memory status
echo "Post-training memory status:" | tee -a "\$MAIN_LOG_FILE"
free -h | tee -a "\$MAIN_LOG_FILE"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | grep "^$gpu_id," | tee -a "\$MAIN_LOG_FILE"

# Force cleanup of Docker resources
docker stop yolo_${model}_gpu${gpu_id}_wandb 2>/dev/null || true
docker system prune -f 2>/dev/null || true

# Small delay between models on same GPU to prevent resource conflicts
sleep 10

EOF_INNER
    done
    
    cat >> "$gpu_script" << EOF_INNER

echo "GPU $gpu_id: All assigned models completed with meaningful W&B names (\$(date))" | tee -a "\$GPU_LOG_DIR/gpu_${gpu_id}_session.log"

# Final cleanup
cleanup
EOF_INNER
    
    chmod +x "$gpu_script"
    echo "Created meaningful W&B-named GPU $gpu_id script: $gpu_script" | tee -a "$SESSION_LOG_DIR/session/main.log"
}

# Create session metadata with meaningful naming info
cat > "$SESSION_LOG_DIR/session/gpu_assignment.json" << EOF_JSON
{
  "session_id": "$EXPERIMENT_SESSION",
  "timestamp": "$(date -Iseconds)",
  "experiment_metadata": {
    "purpose": "$EXPERIMENT_PURPOSE",
    "model_architecture": "$MODEL_ARCH",
    "dataset": "$DATASET_NAME",
    "naming_scheme": "{architecture}_{dataset}_{time}_{weather}_{size}_bs{batch}_{date}"
  },
  "wandb_integration": {
    "enabled": true,
    "project": "$WANDB_PROJECT",
    "dashboard": "https://wandb.ai/shoaib/YOLO_EXP",
    "meaningful_names": true,
    "tagging_enabled": true
  },
  "optimizations": {
    "memory_limit_per_container": "$MEMORY_LIMIT",
    "shared_memory_per_container": "$SHARED_MEMORY_SIZE",
    "max_workers": $MAX_WORKERS,
    "stagger_delay": "$STAGGER_DELAY seconds"
  },
  "models_with_data": $(printf '%s\n' "${SORTED_MODELS[@]}" | jq -R . | jq -s .),
  "gpu_assignment": {
    "gpu_0": [$(printf '"%s",' "${GPU_0_MODELS[@]}" | sed 's/,$/')],
    "gpu_1": [$(printf '"%s",' "${GPU_1_MODELS[@]}" | sed 's/,$/')],
    "gpu_2": [$(printf '"%s",' "${GPU_2_MODELS[@]}" | sed 's/,$/')],
    "gpu_3": [$(printf '"%s",' "${GPU_3_MODELS[@]}" | sed 's/,$/')],
    "gpu_4": [$(printf '"%s",' "${GPU_4_MODELS[@]}" | sed 's/,$/')]
  }
}
EOF_JSON

# Enhanced monitoring function
monitor_training() {
    MONITOR_LOG="$SESSION_LOG_DIR/monitoring/training_monitor.log"
    
    echo "Enhanced Training Monitor with Meaningful W&B Names" | tee "$MONITOR_LOG"
    echo "====================================================" | tee -a "$MONITOR_LOG"
    echo "W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP" | tee -a "$MONITOR_LOG"
    echo "Meaningful naming: {architecture}_{dataset}_{time}_{weather}_{size}_bs{batch}_{date}" | tee -a "$MONITOR_LOG"
    echo "Memory limits: $MEMORY_LIMIT per container" | tee -a "$MONITOR_LOG"
    echo "Shared memory: $SHARED_MEMORY_SIZE per container" | tee -a "$MONITOR_LOG"
    echo "" | tee -a "$MONITOR_LOG"
    
    while true; do
        TIMESTAMP=$(date)
        echo "$TIMESTAMP: System Status Check..." | tee -a "$MONITOR_LOG"
        
        # Overall memory usage
        echo "System Memory:" | tee -a "$MONITOR_LOG"
        free -h | tee -a "$MONITOR_LOG"
        
        # GPU utilization and memory
        echo "GPU Status:" | tee -a "$MONITOR_LOG"
        nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
        while IFS=, read -r gpu_id name gpu_util mem_used mem_total; do
            printf "GPU %d (%s): %3d%% GPU | %5d/%5d MB Memory\\n" "$gpu_id" "$name" "$gpu_util" "$mem_used" "$mem_total" | tee -a "$MONITOR_LOG"
        done
        
        # Active containers with resource usage
        echo "Active Containers with Meaningful W&B Names:" | tee -a "$MONITOR_LOG"
        if docker ps --format "table {{.Names}}\t{{.Status}}\t{{.RunningFor}}" | grep yolo_ | tee -a "$MONITOR_LOG"; then
            # Container memory usage
            docker stats --no-stream --format "table {{.Container}}\t{{.MemUsage}}\t{{.CPUPerc}}" 2>/dev/null | grep yolo_ | tee -a "$MONITOR_LOG" || true
        else
            echo "No active YOLO containers" | tee -a "$MONITOR_LOG"
        fi
        
        echo "📊 W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP" | tee -a "$MONITOR_LOG"
        echo "🏷️ Filter by tags: weather_condition_detection, night, daytime, clear, rain, snow, etc." | tee -a "$MONITOR_LOG"
        echo "----------------------------------------" | tee -a "$MONITOR_LOG"
        
        # Break if no YOLO containers are running
        if ! docker ps | grep -q yolo_; then
            echo "Training complete - no active containers" | tee -a "$MONITOR_LOG"
            break
        fi
        
        sleep 60
    done
}

# Create GPU scripts
echo "" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "Creating GPU training scripts with meaningful W&B names..." | tee -a "$SESSION_LOG_DIR/session/main.log"
create_gpu_script 0 "${GPU_0_MODELS[@]}"
create_gpu_script 1 "${GPU_1_MODELS[@]}"
create_gpu_script 2 "${GPU_2_MODELS[@]}"
create_gpu_script 3 "${GPU_3_MODELS[@]}"
create_gpu_script 4 "${GPU_4_MODELS[@]}"

# Pre-flight checks
echo "" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "Pre-flight system checks..." | tee -a "$SESSION_LOG_DIR/session/main.log"

# Check available resources
echo "Available system resources:" | tee -a "$SESSION_LOG_DIR/session/main.log"
free -h | tee -a "$SESSION_LOG_DIR/session/main.log"
df -h /Shoaib | tee -a "$SESSION_LOG_DIR/session/main.log"

# Docker image verification
if docker image inspect ultralytics/ultralytics:latest >/dev/null 2>&1; then
    echo "✅ Docker image available" | tee -a "$SESSION_LOG_DIR/session/main.log"
else
    echo "⚠ Pulling Docker image..." | tee -a "$SESSION_LOG_DIR/session/main.log"
    docker pull ultralytics/ultralytics:latest | tee -a "$SESSION_LOG_DIR/session/docker_pull.log"
fi

# Test W&B connection and enable it
echo "Testing and enabling W&B with meaningful naming..." | tee -a "$SESSION_LOG_DIR/session/main.log"
docker run --rm --memory=1g --shm-size=1g \
  -e WANDB_API_KEY="$WANDB_API_KEY" \
  -e WANDB_PROJECT="$WANDB_PROJECT" \
  ultralytics/ultralytics:latest \
  sh -c "yolo settings wandb=True > /dev/null && python3 -c \"import wandb; wandb.login(key='$WANDB_API_KEY'); print('✅ W&B integration verified with meaningful naming enabled')\"" 2>&1 | tee -a "$SESSION_LOG_DIR/session/wandb_test.log"

# Start training with staggered startup
echo "" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "Starting training with meaningful W&B names..." | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "Staggered startup delay: $STAGGER_DELAY seconds between GPUs" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "📊 W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "🏷️ Run naming: {architecture}_{dataset}_{time}_{weather}_{size}_bs{batch}_{date}" | tee -a "$SESSION_LOG_DIR/session/main.log"

# Start monitoring
monitor_training &
MONITOR_PID=$!

# Staggered GPU startup to prevent resource conflicts
echo "Starting GPU 0..." | tee -a "$SESSION_LOG_DIR/session/main.log"
"$EXPERIMENT_DIR/gpu_0_training_wandb.sh" &
PID_0=$!

sleep $STAGGER_DELAY
echo "Starting GPU 1..." | tee -a "$SESSION_LOG_DIR/session/main.log"
"$EXPERIMENT_DIR/gpu_1_training_wandb.sh" &
PID_1=$!

sleep $STAGGER_DELAY
echo "Starting GPU 2..." | tee -a "$SESSION_LOG_DIR/session/main.log"
"$EXPERIMENT_DIR/gpu_2_training_wandb.sh" &
PID_2=$!

sleep $STAGGER_DELAY
echo "Starting GPU 3..." | tee -a "$SESSION_LOG_DIR/session/main.log"
"$EXPERIMENT_DIR/gpu_3_training_wandb.sh" &
PID_3=$!

sleep $STAGGER_DELAY
echo "Starting GPU 4..." | tee -a "$SESSION_LOG_DIR/session/main.log"
"$EXPERIMENT_DIR/gpu_4_training_wandb.sh" &
PID_4=$!

echo "All GPU processes started with meaningful W&B names:" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 0: PID $PID_0" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 1: PID $PID_1" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 2: PID $PID_2" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 3: PID $PID_3" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "  GPU 4: PID $PID_4" | tee -a "$SESSION_LOG_DIR/session/main.log"

# Wait for completion
echo "" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "Training in progress with meaningful W&B logging..." | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "Monitor: tail -f $SESSION_LOG_DIR/monitoring/training_monitor.log" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "📊 W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP" | tee -a "$SESSION_LOG_DIR/session/main.log"

wait $PID_0 $PID_1 $PID_2 $PID_3 $PID_4

# Stop monitoring
kill $MONITOR_PID 2>/dev/null || true

# Final cleanup and summary
echo "" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "===================================================" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "🎉 Training completed with meaningful W&B names!" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "End time: $(date)" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "Session: $EXPERIMENT_SESSION" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "Models trained: ${#SORTED_MODELS[@]}" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "📊 W&B Project: https://wandb.ai/shoaib/YOLO_EXP" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "🏷️ Search experiments by meaningful names and tags!" | tee -a "$SESSION_LOG_DIR/session/main.log"
echo "===================================================" | tee -a "$SESSION_LOG_DIR/session/main.log"

# Cleanup
rm -f "$EXPERIMENT_DIR"/gpu_*_training_wandb.sh
docker system prune -f >/dev/null 2>&1 || true

echo ""
echo "🚀 Training complete with meaningful W&B names!"
echo "📊 W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP"
echo "🏷️ Experiments are now easily searchable and comparable!"
