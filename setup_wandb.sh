#!/bin/bash
# Setup W&B integration for YOLO experiments

echo "🔧 Setting up Weights & Biases Integration"
echo "=========================================="

# W&B Configuration
WANDB_API_KEY="82a0af04709dadde3e7046b079f2bd81cbee2698"
WANDB_PROJECT="YOLO_EXP"

echo "API Key: ${WANDB_API_KEY:0:8}..."
echo "Project: $WANDB_PROJECT"

# Create W&B config directory
mkdir -p ~/.config/wandb
mkdir -p /Shoaib/wandb_config

# Create W&B settings file
cat > /Shoaib/wandb_config/settings << EOF_SETTINGS
[default]
project = $WANDB_PROJECT
entity = 
api_key = $WANDB_API_KEY
base_url = https://api.wandb.ai
EOF_SETTINGS

# Create environment file for Docker containers
cat > /Shoaib/wandb_config/wandb_env << EOF_ENV
export WANDB_API_KEY="$WANDB_API_KEY"
export WANDB_PROJECT="$WANDB_PROJECT"
export WANDB_MODE="online"
export WANDB_SILENT="false"
export WANDB_CONSOLE="auto"
export WANDB_DIR="/Shoaib/logs"
EOF_ENV

# Create W&B initialization script for Docker
cat > /Shoaib/wandb_config/init_wandb.py << EOF_INIT
#!/usr/bin/env python3
import wandb
import os
import sys

# Set W&B environment variables
os.environ["WANDB_API_KEY"] = "$WANDB_API_KEY"
os.environ["WANDB_PROJECT"] = "$WANDB_PROJECT"
os.environ["WANDB_MODE"] = "online"

def setup_wandb():
    """Initialize W&B for YOLO experiments"""
    try:
        # Login to W&B
        wandb.login(key="$WANDB_API_KEY")
        
        print("✅ W&B login successful")
        print(f"📊 Project: $WANDB_PROJECT")
        
        return True
    except Exception as e:
        print(f"❌ W&B setup failed: {e}")
        return False

if __name__ == "__main__":
    setup_wandb()
EOF_INIT

chmod +x /Shoaib/wandb_config/init_wandb.py

echo ""
echo "✅ W&B configuration created:"
echo "   Config dir: /Shoaib/wandb_config/"
echo "   Settings: /Shoaib/wandb_config/settings"
echo "   Environment: /Shoaib/wandb_config/wandb_env"
echo "   Init script: /Shoaib/wandb_config/init_wandb.py"

# Test W&B setup in Docker
echo ""
echo "🧪 Testing W&B setup in Docker container..."

TEST_CMD="docker run --rm \
  -v /Shoaib:/Shoaib \
  -e WANDB_API_KEY='$WANDB_API_KEY' \
  -e WANDB_PROJECT='$WANDB_PROJECT' \
  -e WANDB_MODE='online' \
  ultralytics/ultralytics:latest \
  python3 -c \"
import wandb
import os
print('W&B Version:', wandb.__version__)
try:
    wandb.login(key='$WANDB_API_KEY')
    print('✅ W&B login successful')
    print('📊 Project:', '$WANDB_PROJECT')
except Exception as e:
    print('❌ W&B login failed:', e)
\""

echo "Running test command..."
eval $TEST_CMD

echo ""
echo "🚀 W&B integration ready!"
echo "   Access your experiments at: https://wandb.ai/<username>/YOLO_EXP"
