#!/bin/bash
# Real-time training monitor with centralized logging

if [ -z "$1" ]; then
    echo "Usage: $0 <session_id>"
    echo "Example: $0 bdd100k_parallel_20250916_014200"
    echo ""
    echo "Available sessions:"
    ls -1 /Shoaib/logs/ | grep bdd100k_parallel_ | tail -5
    exit 1
fi

SESSION_ID="$1"
SESSION_LOG_DIR="/Shoaib/logs/$SESSION_ID"

if [ ! -d "$SESSION_LOG_DIR" ]; then
    echo "❌ Session directory not found: $SESSION_LOG_DIR"
    exit 1
fi

echo "🚀 BDD100k Training Monitor - Session: $SESSION_ID"
echo "================================================="
echo "Press Ctrl+C to exit monitoring"
echo "Log Directory: $SESSION_LOG_DIR"
echo ""

MONITOR_LOG="$SESSION_LOG_DIR/monitoring/manual_monitor_$(date +%H%M%S).log"
mkdir -p "$SESSION_LOG_DIR/monitoring"

while true; do
    clear
    echo "🚀 BDD100k Training Monitor - $(date)" | tee -a "$MONITOR_LOG"
    echo "Session: $SESSION_ID" | tee -a "$MONITOR_LOG"  
    echo "=================================================" | tee -a "$MONITOR_LOG"
    
    # GPU Status
    echo ""
    echo "🔥 GPU Utilization:" | tee -a "$MONITOR_LOG"
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits | \
    while IFS=, read -r gpu_id name gpu_util mem_used mem_total temp; do
        printf "GPU %d: %3d%% GPU | %5d/%5d MB Memory | %2d°C\n" "$gpu_id" "$gpu_util" "$mem_used" "$mem_total" "$temp" | tee -a "$MONITOR_LOG"
    done
    
    # Active containers
    echo "" | tee -a "$MONITOR_LOG"
    echo "🐳 Active Training Containers:" | tee -a "$MONITOR_LOG"
    if docker ps --format "table {{.Names}}\t{{.Status}}\t{{.RunningFor}}" | grep yolo_; then
        docker ps --format "{{.Names}} | {{.Status}} | {{.RunningFor}}" | grep yolo_ | tee -a "$MONITOR_LOG"
    else
        echo "No active YOLO training containers" | tee -a "$MONITOR_LOG"
    fi
    
    # Training progress from centralized logs
    echo "" | tee -a "$MONITOR_LOG"
    echo "📊 Training Progress (Latest from centralized logs):" | tee -a "$MONITOR_LOG"
    
    for gpu_dir in "$SESSION_LOG_DIR/gpu_logs"/gpu_*; do
        if [ -d "$gpu_dir" ]; then
            gpu_id=$(basename "$gpu_dir" | sed 's/gpu_//')
            echo "--- GPU $gpu_id ---" | tee -a "$MONITOR_LOG"
            
            if [ -f "$gpu_dir/gpu_${gpu_id}_session.log" ]; then
                last_activity=$(tail -3 "$gpu_dir/gpu_${gpu_id}_session.log" | head -1)
                printf "  Last: %s\n" "$last_activity" | tee -a "$MONITOR_LOG"
            fi
        fi
    done
    
    # Model progress
    echo "" | tee -a "$MONITOR_LOG"
    echo "🤖 Individual Model Status:" | tee -a "$MONITOR_LOG"
    model_count=0
    for model_dir in "$SESSION_LOG_DIR/model_logs"/*; do
        if [ -d "$model_dir" ]; then
            model_name=$(basename "$model_dir")
            log_file="$model_dir/${model_name}_training.log"
            
            if [ -f "$log_file" ]; then
                # Look for epoch information or status
                last_epoch=$(tail -10 "$log_file" | grep -E "(Epoch|epoch|loss)" | tail -1 | head -c 60)
                if [ -n "$last_epoch" ]; then
                    printf "  %-20s: %s\n" "$model_name" "$last_epoch" | tee -a "$MONITOR_LOG"
                else
                    status=$(tail -2 "$log_file" | head -1 | head -c 50)
                    printf "  %-20s: %s\n" "$model_name" "$status" | tee -a "$MONITOR_LOG"
                fi
                model_count=$((model_count + 1))
            fi
        fi
    done
    
    # Summary stats
    echo "" | tee -a "$MONITOR_LOG"
    echo "📈 Session Summary:" | tee -a "$MONITOR_LOG"
    echo "  Models in progress: $model_count/16" | tee -a "$MONITOR_LOG"
    echo "  Session directory: $SESSION_LOG_DIR" | tee -a "$MONITOR_LOG"
    
    # Disk usage
    echo "" | tee -a "$MONITOR_LOG"
    echo "💾 Disk Usage:" | tee -a "$MONITOR_LOG"
    du -sh "$SESSION_LOG_DIR"/* 2>/dev/null | tee -a "$MONITOR_LOG"
    
    echo "" | tee -a "$MONITOR_LOG"
    echo "🔄 Refreshing in 30 seconds... (Ctrl+C to exit)" | tee -a "$MONITOR_LOG"
    echo "Log file: $MONITOR_LOG" | tee -a "$MONITOR_LOG"
    
    sleep 30
done
