#!/bin/bash
# Quick start script for BDD100k YOLO experiments with W&B

echo "🚀 BDD100k YOLO Experiments - Quick Start"
echo "=========================================="
echo ""

cd /Shoaib/Experiment

echo "🎯 Available Training Options:"
echo ""
echo "1. 🌟 PARALLEL TRAINING WITH W&B + CENTRALIZED LOGS - RECOMMENDED:"
echo "   ./run_parallel_training_with_wandb.sh"
echo "   ↳ Trains all 16 models simultaneously across 5 RTX 3090 GPUs"
echo "   ↳ Real-time W&B logging and beautiful web dashboards"
echo "   ↳ All logs saved to timestamped session in /Shoaib/logs/"
echo "   ↳ Project: YOLO_EXP at https://wandb.ai/shoaib/YOLO_EXP"
echo "   ↳ Estimated completion: 8-12 hours"
echo ""
echo "2. 📊 Monitor Training Progress:"
echo "   ./monitor_training_centralized.sh <session_id>"
echo "   ↳ Real-time monitoring with centralized logs"
echo ""
echo "3. 🔍 Log Viewer & Analysis:"
echo "   ./log_viewer.sh list                    # List all sessions"
echo "   ./log_viewer.sh session <session_id>    # Session overview"
echo "   ./log_viewer.sh model <session_id> <model_name>  # Model logs"
echo "   ./log_viewer.sh tail <session_id> <model_name>   # Follow model"
echo ""
echo "4. Alternative Options:"
echo "   ./run_parallel_training_with_centralized_logs.sh  # Without W&B"
echo "   ./run_parallel_training_fixed.sh                  # Basic parallel"
echo "   ./scripts/dawn_dusk_clear.sh                      # Single model"
echo ""
echo "5. Results evaluation (after training):"
echo "   python3 scripts/generate_training_summary.py"
echo "   ↳ Generate performance comparison and plots"
echo ""

echo "💡 Recommended Workflow with W&B:"
echo "=================================="
echo "Terminal 1: ./run_parallel_training_with_wandb.sh"
echo "Terminal 2: ./monitor_training_centralized.sh <session_id>"
echo "Terminal 3: Open https://wandb.ai/shoaib/YOLO_EXP in browser"
echo ""

echo "🌟 W&B Integration Features:"
echo "============================"
echo "✅ Real-time metrics tracking (loss, mAP, precision, recall)"
echo "✅ Beautiful interactive plots and visualizations"
echo "✅ Model comparison across all 16 combinations"
echo "✅ GPU utilization and system metrics"
echo "✅ Hyperparameter tracking and experiment management"
echo "✅ Model artifacts and checkpoint storage"
echo "✅ Share results with team via web dashboard"
echo "✅ Export data for papers and presentations"
echo ""

echo "🛠️ Complete Logging System:"
echo "============================"
echo "📊 W&B Dashboard: Real-time metrics and visualizations"
echo "📁 Centralized Logs: /Shoaib/logs/<session_id>/"
echo "    📁 session/     - Main logs, GPU info, assignments"
echo "    🔥 gpu_logs/    - Per-GPU training sessions"
echo "    🤖 model_logs/  - Individual model training logs"
echo "    📊 wandb_logs/  - W&B specific logs and artifacts"
echo "    📈 results/     - Final results and summaries"
echo "📝 Local Logs: /Shoaib/Experiment/logs/ (backup)"
echo ""

echo "📁 Current experiment structure:"
find /Shoaib/Experiment -maxdepth 2 -type d | head -15

echo ""
echo "🔧 GPU Status:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits | \
while IFS=, read -r gpu_id name mem_total; do
    printf "  GPU %d: %s (%d GB VRAM)\n" "$gpu_id" "$name" $((mem_total/1024))
done

echo ""
echo "🐳 Docker Image Status:"
if docker image inspect ultralytics/ultralytics:latest >/dev/null 2>&1; then
    echo "✅ ultralytics/ultralytics:latest - Ready"
else
    echo "⚠️  ultralytics/ultralytics:latest - Not found (will be pulled automatically)"
fi

echo ""
echo "📊 W&B Integration Status:"
if [ -d "/Shoaib/wandb_config" ]; then
    echo "✅ W&B configuration ready"
    echo "   Project: YOLO_EXP"
    echo "   API Key: 82a0af04... (configured)"
    echo "   Dashboard: https://wandb.ai/shoaib/YOLO_EXP"
else
    echo "⚠️  W&B configuration not found - will be created automatically"
fi

echo ""
echo "📂 Centralized Logs Directory:"
if [ -d "/Shoaib/logs" ]; then
    echo "✅ /Shoaib/logs created and ready"
    if [ "$(ls -A /Shoaib/logs 2>/dev/null)" ]; then
        echo "📊 Previous sessions found:"
        ls -1 /Shoaib/logs/ | grep bdd100k_parallel_ | tail -3 | while read session; do
            echo "    $session"
        done
    else
        echo "📁 Empty - ready for first training session"
    fi
else
    echo "❌ /Shoaib/logs not found - will be created automatically"
fi

echo ""
echo "✅ All systems ready! Recommended command:"
echo "🌟 ./run_parallel_training_with_wandb.sh"
echo ""
echo "📖 For help with logs: ./log_viewer.sh help"
echo "🌐 W&B Dashboard: https://wandb.ai/shoaib/YOLO_EXP"

# Show experiment overview
echo ""
echo "📈 Experiment Overview:"
echo "======================="
echo "16 Models × 5 GPUs × W&B Tracking = Complete ML Experiment"
echo ""
echo "Dawn/Dusk (6 models): clear, overcast, partly_cloudy, rainy, snowy, undefined"
echo "Daytime (6 models): clear, overcast, partly_cloudy, rainy, snowy, undefined" 
echo "Night (4 models): clear, rainy, snowy, undefined"
echo ""
echo "Each model will appear as a separate run in your W&B project!"
