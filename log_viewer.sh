#!/bin/bash
# BDD100k Training Log Viewer

LOGS_DIR="/Shoaib/logs"

show_help() {
    echo "🔍 BDD100k Training Log Viewer"
    echo "==============================="
    echo ""
    echo "Usage: $0 [command] [options]"
    echo ""
    echo "Commands:"
    echo "  list                    - List all training sessions"
    echo "  session <session_id>    - Show session overview"
    echo "  gpu <session_id> <gpu>  - Show GPU-specific logs"
    echo "  model <session_id> <model> - Show model training log"
    echo "  monitor <session_id>    - Follow training progress"
    echo "  tail <session_id> <model> - Follow specific model log"
    echo ""
    echo "Examples:"
    echo "  $0 list"
    echo "  $0 session bdd100k_parallel_20250916_014200"
    echo "  $0 gpu bdd100k_parallel_20250916_014200 0"
    echo "  $0 model bdd100k_parallel_20250916_014200 night_clear"
    echo "  $0 tail bdd100k_parallel_20250916_014200 dawn_dusk_clear"
}

list_sessions() {
    echo "📁 Available Training Sessions:"
    echo "================================"
    if [ ! -d "$LOGS_DIR" ] || [ -z "$(ls -A $LOGS_DIR 2>/dev/null)" ]; then
        echo "No training sessions found in $LOGS_DIR"
        return
    fi
    
    for session_dir in "$LOGS_DIR"/bdd100k_parallel_*; do
        if [ -d "$session_dir" ]; then
            session_id=$(basename "$session_dir")
            
            # Get session info
            if [ -f "$session_dir/session_summary.json" ]; then
                status=$(jq -r '.status' "$session_dir/session_summary.json" 2>/dev/null || echo "unknown")
                start_time=$(jq -r '.start_time' "$session_dir/session_summary.json" 2>/dev/null || echo "unknown")
            else
                status="in-progress"
                start_time=$(stat -c %y "$session_dir" | cut -d'.' -f1)
            fi
            
            # Count logs
            model_count=$(find "$session_dir/model_logs" -name "*.log" 2>/dev/null | wc -l)
            
            printf "  %-30s | %-12s | %s | %d models\n" "$session_id" "$status" "$start_time" "$model_count"
        fi
    done
}

show_session() {
    local session_id="$1"
    local session_dir="$LOGS_DIR/$session_id"
    
    if [ ! -d "$session_dir" ]; then
        echo "❌ Session not found: $session_id"
        return 1
    fi
    
    echo "📊 Session Overview: $session_id"
    echo "================================================="
    
    # Session summary
    if [ -f "$session_dir/session_summary.json" ]; then
        echo "Summary:"
        jq -r '
            "  Status: " + .status + 
            "\n  Start Time: " + .start_time + 
            "\n  Models: " + (.models_trained | tostring) + 
            "\n  GPUs: " + (.gpus_used | tostring) +
            "\n  Log Directory: " + .log_directory
        ' "$session_dir/session_summary.json"
    fi
    
    echo ""
    echo "📁 Directory Structure:"
    tree "$session_dir" -L 2 2>/dev/null || find "$session_dir" -maxdepth 2 -type d | sort
    
    echo ""
    echo "💾 Directory Sizes:"
    du -sh "$session_dir"/*
    
    echo ""
    echo "🤖 Model Training Status:"
    for model_dir in "$session_dir/model_logs"/*; do
        if [ -d "$model_dir" ]; then
            model_name=$(basename "$model_dir")
            log_file="$model_dir/${model_name}_training.log"
            
            if [ -f "$log_file" ]; then
                # Check if training completed
                if grep -q "Training completed successfully" "$log_file"; then
                    status="✅ Completed"
                elif grep -q "Training failed" "$log_file"; then
                    status="❌ Failed"
                elif [ -s "$log_file" ]; then
                    status="🔄 In Progress"
                else
                    status="⏳ Not Started"
                fi
                
                printf "  %-25s: %s\n" "$model_name" "$status"
            else
                printf "  %-25s: ⏳ Not Started\n" "$model_name"
            fi
        fi
    done
}

show_gpu_logs() {
    local session_id="$1"
    local gpu_id="$2"
    local session_dir="$LOGS_DIR/$session_id"
    local gpu_log="$session_dir/gpu_logs/gpu_${gpu_id}/gpu_${gpu_id}_session.log"
    
    if [ ! -f "$gpu_log" ]; then
        echo "❌ GPU $gpu_id log not found for session: $session_id"
        return 1
    fi
    
    echo "🔥 GPU $gpu_id Log - Session: $session_id"
    echo "================================================="
    cat "$gpu_log"
}

show_model_log() {
    local session_id="$1"
    local model_name="$2"
    local session_dir="$LOGS_DIR/$session_id"
    local model_log="$session_dir/model_logs/$model_name/${model_name}_training.log"
    
    if [ ! -f "$model_log" ]; then
        echo "❌ Model '$model_name' log not found for session: $session_id"
        echo "Available models:"
        ls "$session_dir/model_logs/" 2>/dev/null || echo "No models found"
        return 1
    fi
    
    echo "🤖 Model '$model_name' Training Log - Session: $session_id"
    echo "================================================="
    cat "$model_log"
}

tail_model_log() {
    local session_id="$1"
    local model_name="$2"
    local session_dir="$LOGS_DIR/$session_id"
    local model_log="$session_dir/model_logs/$model_name/${model_name}_training.log"
    
    if [ ! -f "$model_log" ]; then
        echo "❌ Model '$model_name' log not found for session: $session_id"
        return 1
    fi
    
    echo "🤖 Following Model '$model_name' Training Log - Session: $session_id"
    echo "Press Ctrl+C to exit"
    echo "================================================="
    tail -f "$model_log"
}

# Main command handling
case "$1" in
    "list"|"ls")
        list_sessions
        ;;
    "session"|"show")
        if [ -z "$2" ]; then
            echo "❌ Please provide a session ID"
            echo "Use '$0 list' to see available sessions"
            exit 1
        fi
        show_session "$2"
        ;;
    "gpu")
        if [ -z "$2" ] || [ -z "$3" ]; then
            echo "❌ Please provide session ID and GPU ID"
            echo "Usage: $0 gpu <session_id> <gpu_id>"
            exit 1
        fi
        show_gpu_logs "$2" "$3"
        ;;
    "model")
        if [ -z "$2" ] || [ -z "$3" ]; then
            echo "❌ Please provide session ID and model name"
            echo "Usage: $0 model <session_id> <model_name>"
            exit 1
        fi
        show_model_log "$2" "$3"
        ;;
    "monitor")
        if [ -z "$2" ]; then
            echo "❌ Please provide a session ID"
            echo "Use '$0 list' to see available sessions"
            exit 1
        fi
        ./monitor_training_centralized.sh "$2"
        ;;
    "tail"|"follow")
        if [ -z "$2" ] || [ -z "$3" ]; then
            echo "❌ Please provide session ID and model name"
            echo "Usage: $0 tail <session_id> <model_name>"
            exit 1
        fi
        tail_model_log "$2" "$3"
        ;;
    "help"|"-h"|"--help"|"")
        show_help
        ;;
    *)
        echo "❌ Unknown command: $1"
        show_help
        exit 1
        ;;
esac
