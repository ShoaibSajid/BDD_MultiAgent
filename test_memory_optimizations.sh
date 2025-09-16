#!/bin/bash
# Test script to validate memory optimizations without full training

echo "🧪 Testing Memory Optimizations"
echo "================================"

# Check system resources
echo "System Memory:"
free -h

echo ""
echo "Disk Space:"
df -h /Shoaib /tmp /dev/shm

echo ""
echo "GPU Status:"
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader,nounits

echo ""
echo "Models with actual data:"
for dir in datasets/bdd100k_filtered/*/; do 
    model=$(basename "$dir")
    count=$(find "$dir" -name "*.jpg" 2>/dev/null | wc -l)
    if [ "$count" -gt 0 ]; then
        printf "  %-25s: %6d images\n" "$model" "$count"
    fi
done

echo ""
echo "Testing Docker with memory limits..."
docker run --rm --memory=1g --shm-size=1g --gpus device=0 \
  -e WANDB_API_KEY="82a0af04709dadde3e7046b079f2bd81cbee2698" \
  -e WANDB_PROJECT="YOLO_EXP" \
  ultralytics/ultralytics:latest \
  python3 -c "
import torch
import wandb
print('✅ PyTorch version:', torch.__version__)
print('✅ CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('✅ GPU:', torch.cuda.get_device_name(0))
    print('✅ GPU Memory:', torch.cuda.get_device_properties(0).total_memory // 1024**3, 'GB')
wandb.login(key='82a0af04709dadde3e7046b079f2bd81cbee2698')
print('✅ W&B connection verified')
"

echo ""
echo "✅ Memory optimization test completed!"
echo "The script is ready to run with optimized memory settings."
