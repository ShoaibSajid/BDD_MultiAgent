# BDD100k Weather Condition Detection with YOLOv8

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-orange.svg)](https://pytorch.org)
[![Docker](https://img.shields.io/badge/Docker-Latest-blue.svg)](https://docker.com)
[![Weights & Biases](https://img.shields.io/badge/W&B-Experiment_Tracking-yellow.svg)](https://wandb.ai)

## 🎯 Experiment Overview

This project implements **parallel YOLOv8 training** across multiple weather conditions using the **BDD100k dataset**. The experiment focuses on training specialized object detection models for different weather and lighting conditions to improve autonomous driving perception in diverse environmental scenarios.

### 🌦️ Weather Conditions Studied
- **Clear conditions** (day/night)
- **Rainy conditions** (day/night) 
- **Snowy conditions** (day/night)
- **Overcast conditions** (daytime)
- **Partly cloudy conditions** (daytime)
- **Mixed/undefined conditions** (day/night)

## 🏗️ Architecture

### 🖥️ Hardware Setup
- **5x NVIDIA RTX 3090** (24GB VRAM each)
- **376GB System RAM**
- **840GB NVMe Storage**
- **Ubuntu Linux Environment**

### 🐳 Containerization
- **Docker-based training** using `ultralytics/ultralytics:latest`
- **Resource isolation**: 16GB RAM + 8GB shared memory per container
- **GPU allocation**: 1 dedicated GPU per 2 models (load balanced)

### 📊 Experiment Tracking
- **Weights & Biases (W&B)** integration for comprehensive logging
- **Meaningful run names**: `{architecture}_{dataset}_{time}_{weather}_{size}_bs{batch}_{date}`
- **Centralized logging** with session-based organization

## 📁 Project Structure

```
/Shoaib/Experiment/
├── configs/                           # YOLO configuration files
│   ├── daytime/                       # Daytime condition configs
│   │   ├── daytime_clear.yaml
│   │   ├── daytime_overcast.yaml
│   │   ├── daytime_partly_cloudy.yaml
│   │   ├── daytime_rainy.yaml
│   │   ├── daytime_snowy.yaml
│   │   └── daytime_undefined.yaml
│   └── night/                         # Night condition configs  
│       ├── night_clear.yaml
│       ├── night_rainy.yaml
│       ├── night_snowy.yaml
│       └── night_undefined.yaml
├── datasets/                          # Dataset storage
│   └── bdd100k_filtered/             # Filtered BDD100k data
│       ├── daytime_clear/            # 62,240 images
│       ├── daytime_overcast/         # 38,836 images
│       ├── daytime_partly_cloudy/    # 23,074 images  
│       ├── daytime_rainy/            # 8,384 images
│       ├── daytime_snowy/            # 10,115 images
│       ├── daytime_undefined/        # 29,224 images
│       ├── night_clear/              # 107,439 images
│       ├── night_rainy/              # 10,121 images
│       ├── night_snowy/              # 6,574 images
│       └── night_undefined/          # 1,621 images
├── models/                           # Trained model outputs
├── logs/                            # Centralized experiment logs
├── scripts/                         # Training orchestration
│   ├── run_parallel_training_with_wandb_meaningful_names.sh
│   ├── test_wandb_training.sh
│   └── generate_training_summary.py
└── docs/                           # Documentation
    ├── README.md
    ├── .cursorrules
    ├── MEMORY_OPTIMIZATIONS_SUMMARY.md
    └── WandB_FIX_SUMMARY.md
```

## 🚀 Quick Start

### Prerequisites
- Docker with GPU support (nvidia-docker)
- NVIDIA drivers (compatible with CUDA 12.4)
- 100GB+ available storage
- Weights & Biases account and API key

### 1. Environment Setup
```bash
cd /Shoaib/Experiment

# Verify GPU availability
nvidia-smi

# Check Docker GPU support
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu20.04 nvidia-smi
```

### 2. Run Complete Experiment
```bash
# Execute optimized parallel training
./run_parallel_training_with_wandb_meaningful_names.sh

# Monitor progress
tail -f /Shoaib/logs/bdd100k_parallel_*/monitoring/training_monitor.log
```

### 3. Quick Test (Single Model)
```bash
# Test with minimal configuration
./test_wandb_training.sh
```

## 📊 Dataset Details

### 📈 Dataset Distribution
| Weather Condition | Time Period | Images | Batch Size | Size Category |
|-------------------|-------------|--------|------------|---------------|
| Clear | Night | 107,439 | 8 | X-Large |
| Clear | Day | 62,240 | 8 | Large |
| Overcast | Day | 38,836 | 12 | Large |
| Undefined | Day | 29,224 | 12 | Medium |
| Partly Cloudy | Day | 23,074 | 16 | Medium |
| Snowy | Day | 10,115 | 16 | Small |
| Rainy | Night | 10,121 | 16 | Small |
| Rainy | Day | 8,384 | 16 | Small |
| Snowy | Night | 6,574 | 16 | Small |
| Undefined | Night | 1,621 | 24 | X-Small |

**Total Images**: 297,648 across 10 weather/time combinations

### 🏷️ Object Classes (13 categories)
- Pedestrian, Rider, Car, Truck, Bus, Train
- Motorcycle, Bicycle, Traffic Light, Traffic Sign  
- Other Vehicle, Trailer, Other Person

## 🔧 Memory & Performance Optimizations

### 🧠 Memory Management
- **Dynamic batch sizing** based on dataset size
- **Shared memory allocation**: 8GB per container
- **RAM limits**: 16GB per container
- **Worker optimization**: 4 workers per container

### ⚡ Performance Features
- **Staggered startup**: 30-second delays between GPUs
- **Load balancing**: GPU assignment based on dataset sizes
- **Automatic cleanup**: Resource management and monitoring
- **Fault tolerance**: Error handling and recovery

### 🔄 GPU Assignment Strategy
```
GPU 0: night_clear (107k) + daytime_snowy (10k) = 117k images
GPU 1: daytime_clear (62k) + night_rainy (10k) = 72k images  
GPU 2: daytime_overcast (39k) + daytime_rainy (8k) = 47k images
GPU 3: daytime_undefined (29k) + night_snowy (7k) = 36k images
GPU 4: daytime_partly_cloudy (23k) + night_undefined (2k) = 25k images
```

## 📈 Weights & Biases Integration

### 🏷️ Run Naming Convention
Format: `{architecture}_{dataset}_{time}_{weather}_{size}_bs{batch}_{date}`

Examples:
- `yolov8n_bdd100k_night_clear_xlarge_bs8_0916`
- `yolov8n_bdd100k_daytime_overcast_large_bs12_0916`
- `yolov8n_bdd100k_night_snow_small_bs16_0916`

### 🏷️ Tagging System
- **GPU Tags**: `gpu0`, `gpu1`, `gpu2`, `gpu3`, `gpu4`
- **Purpose**: `weather_condition_detection`
- **Time**: `night`, `daytime`
- **Weather**: `clear`, `rain`, `snow`, `overcast`, `mixed`, `partial_cloud`
- **Size**: `xlarge`, `large`, `medium`, `small`, `xsmall`
- **Batch**: `batch8`, `batch12`, `batch16`, `batch24`

### 📊 Metrics Tracked
- Training/validation loss curves
- mAP scores across weather conditions
- Class-wise performance metrics
- Training time and resource usage
- Model convergence patterns

## 🛠️ Training Configuration

### 🎯 Model Parameters
- **Architecture**: YOLOv8n (nano version)
- **Image size**: 640x640 pixels
- **Epochs**: 100 (with early stopping)
- **Patience**: 20 epochs
- **Save period**: Every 10 epochs
- **AMP**: Enabled (Automatic Mixed Precision)

### 🔄 Data Augmentation
- HSV color space augmentation
- Random scaling and translation
- Horizontal flipping
- Mosaic and mixup augmentation
- Auto-augmentation (RandAugment)

## 📋 Experiment Monitoring

### 📊 Real-time Monitoring
```bash
# System resource monitoring
tail -f /Shoaib/logs/bdd100k_parallel_*/monitoring/training_monitor.log

# Individual model progress
tail -f /Shoaib/logs/bdd100k_parallel_*/model_logs/night_clear/night_clear_training.log

# GPU utilization
watch -n 5 nvidia-smi
```

### 🔍 Log Locations
- **Session logs**: `/Shoaib/logs/bdd100k_parallel_*/session/`
- **Model logs**: `/Shoaib/logs/bdd100k_parallel_*/model_logs/`
- **GPU logs**: `/Shoaib/logs/bdd100k_parallel_*/gpu_logs/`
- **W&B logs**: `/Shoaib/logs/bdd100k_parallel_*/wandb_logs/`

## 🐛 Troubleshooting

### 🔧 Common Issues

#### Memory Issues
```bash
# Check memory usage
free -h
docker stats

# If OOM errors occur:
# 1. Reduce batch sizes in the script
# 2. Increase Docker memory limits
# 3. Reduce worker count
```

#### GPU Issues  
```bash
# Check GPU availability
nvidia-smi

# If GPU not detected in Docker:
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu20.04 nvidia-smi
```

#### W&B Connection Issues
```bash
# Test W&B connection
docker run --rm -e WANDB_API_KEY="your_key" ultralytics/ultralytics:latest \
  python3 -c "import wandb; wandb.login(); print('W&B OK')"
```

#### Container Naming Conflicts
```bash
# Clean up conflicting containers
docker stop $(docker ps -q --filter "name=yolo_")
docker system prune -f
```

## 📚 Documentation

- **Memory Optimizations**: `MEMORY_OPTIMIZATIONS_SUMMARY.md`
- **W&B Integration**: `WandB_FIX_SUMMARY.md`
- **Cursor IDE Rules**: `.cursorrules`

## 🔬 Research Applications

### 🎯 Experiment Goals
1. **Weather Robustness**: Evaluate YOLO performance across weather conditions
2. **Specialized Models**: Train condition-specific models vs. general models
3. **Data Efficiency**: Analyze performance vs. dataset size relationships
4. **Resource Optimization**: Benchmark multi-GPU training efficiency

### 📊 Expected Outcomes
- Performance metrics by weather condition
- Model comparison across environmental scenarios  
- Training efficiency analysis
- Resource utilization optimization recommendations

## 🤝 Contributing

### 📝 Code Style
- Follow PEP 8 for Python code
- Use meaningful variable names
- Document complex functions
- Include error handling

### 🧪 Testing
```bash
# Run quick test before full experiment
./test_wandb_training.sh

# Validate configuration files
python scripts/validate_configs.py
```

## 📄 License

This experiment is conducted for research purposes under the terms of the BDD100k dataset license.

## 🙏 Acknowledgments

- **Berkeley DeepDrive** for the BDD100k dataset
- **Ultralytics** for YOLOv8 implementation  
- **Weights & Biases** for experiment tracking
- **NVIDIA** for GPU compute capabilities

---

## 🚀 Ready to Train!

Execute the complete experiment:
```bash
./run_parallel_training_with_wandb_meaningful_names.sh
```

Monitor your experiments: [W&B Dashboard](https://wandb.ai/shoaib/)

---

*Last updated: September 16, 2025*
