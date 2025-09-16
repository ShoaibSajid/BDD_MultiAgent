# BDD100k Multi-Agent Weather Condition Detection

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)](https://ultralytics.com)
[![Docker](https://img.shields.io/badge/Docker-Containerized-blue.svg)](https://docker.com)
[![W&B](https://img.shields.io/badge/W%26B-Experiment%20Tracking-yellow.svg)](https://wandb.ai)

A comprehensive **multi-agent training system** for weather condition detection using **YOLOv8** on the **BDD100k dataset**. This project implements parallel training across **5 NVIDIA RTX 3090 GPUs** with intelligent resource management, containerization, and advanced experiment tracking.

## 🎯 Project Overview

### Core Objectives
- **Train 10 specialized YOLO models** for different weather conditions
- **Parallel GPU utilization** across 5 RTX 3090s (24GB each)
- **Memory-optimized containerization** with Docker
- **Advanced experiment tracking** with Weights & Biases
- **Automated resource management** and monitoring

### Weather Conditions Covered
| Time Period | Weather Conditions |
|-------------|-------------------|
| **Daytime** | Clear, Overcast, Partly Cloudy, Rainy, Snowy, Undefined |
| **Night** | Clear, Rainy, Snowy, Undefined |
| **Dawn/Dusk** | Clear, Overcast, Partly Cloudy, Rainy, Snowy, Undefined |

## 🏗️ Architecture

### Multi-Agent Training System
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   GPU 0 Agent   │    │   GPU 1 Agent   │    │   GPU 2 Agent   │
│  daytime_clear  │    │ daytime_overcast│    │daytime_partly.. │
│  dawn_dusk_clear│    │dawn_dusk_overcast│   │dawn_dusk_partly.│
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
         ┌─────────────────┐    ┌┴─────────────────┐
         │   GPU 3 Agent   │    │   GPU 4 Agent   │
         │ daytime_rainy   │    │  daytime_snowy  │
         │   night_clear   │    │   night_rainy   │
         │dawn_dusk_rainy  │    │ dawn_dusk_snowy │
         └─────────────────┘    └─────────────────┘
```

### Dataset Organization
- **Total Images**: ~297,000 filtered BDD100k images
- **Size Categories**: XLarge (>100k), Large (50-100k), Medium (20-50k), Small (5-20k), XSmall (<5k)
- **Memory Optimization**: Intelligent batch sizing based on dataset size and GPU memory

## 🚀 Quick Start

### Prerequisites
- **5x NVIDIA RTX 3090 GPUs** (24GB VRAM each)
- **Ubuntu Linux** with NVIDIA drivers 550.163.01+
- **Docker** with nvidia-container-toolkit
- **376GB+ System RAM**
- **CUDA 12.4** compatibility

### 1. Clone Repository
```bash
git clone https://github.com/ShoaibSajid/BDD_MultiAgent.git
cd BDD_MultiAgent
```

### 2. Setup Environment
```bash
# Configure Weights & Biases
./setup_wandb.sh

# Test single model training
./test_wandb_training.sh
```

### 3. Run Parallel Training
```bash
# Start all 10 models across 5 GPUs
./run_parallel_training_with_wandb_meaningful_names.sh

# Monitor training progress
./monitor_training_centralized.sh

# View logs
./log_viewer.sh
```

## 📁 Repository Structure

```
BDD_MultiAgent/
├── configs/                    # YAML configurations for each weather condition
│   ├── daytime/               # Daytime weather configs
│   ├── night/                 # Night weather configs
│   └── dawn_dusk/             # Dawn/Dusk weather configs
├── scripts/                   # Individual training scripts per condition
├── datasets/
│   ├── templates/             # Dataset configuration templates
│   └── metadata/              # BDD100k organized metadata and statistics
├── tools/                     # Python utilities and data processing
├── docs/                      # Documentation and summaries
├── *.sh                       # Main orchestration scripts
├── .cursorrules              # Cursor IDE development rules
└── .gitignore                # Excludes heavy files (images, models, logs)
```

## 🔧 Key Features

### 1. Intelligent Resource Management
- **Memory Optimization**: 16GB per container + 8GB shared memory
- **GPU Isolation**: Dedicated GPU assignment per training agent
- **Batch Size Optimization**: Dynamic sizing based on dataset characteristics
- **Resource Monitoring**: Real-time GPU and memory utilization tracking

### 2. Advanced Experiment Tracking
- **Meaningful Run Names**: `{session}_{model}_{weather}_{size}_bs{batch}_{date}`
- **Comprehensive Tagging**: GPU, weather, size, batch size, architecture
- **Model Artifacts**: Automatic saving of best models and checkpoints
- **Performance Metrics**: Loss curves, mAP scores, training efficiency

### 3. Containerized Training
- **Docker Isolation**: Each model trains in isolated container
- **Resource Limits**: Controlled memory and GPU allocation  
- **Environment Consistency**: Reproducible training environments
- **Easy Deployment**: Portable across different systems

### 4. Automated Orchestration
- **Parallel Execution**: Simultaneous training across multiple GPUs
- **Error Recovery**: Automatic restart on container failures
- **Progress Monitoring**: Real-time training status and logs
- **Cleanup Management**: Automatic resource cleanup on completion

## 📊 Weights & Biases Integration

### Run Naming Convention
```
Format: {EXPERIMENT_SESSION}_{model_name}_bs{BATCH_SIZE}_ep{EPOCHS}_{timestamp}
Example: BDD_MultiAgent_daytime_clear_bs8_ep100_1216_143022
```

### Comprehensive Tagging
- **Architecture**: `yolov8n`, `yolov8s`, `yolov8m`, `yolov8l`  
- **Weather**: `clear`, `rainy`, `snowy`, `overcast`, `partly_cloudy`
- **Time**: `daytime`, `night`, `dawn_dusk`
- **Size**: `xlarge`, `large`, `medium`, `small`, `xsmall`
- **Hardware**: `rtx3090`, `multi_gpu`, `gpu_0` through `gpu_4`

## 💻 Usage Examples

### Single Model Training
```bash
# Train daytime clear weather model on GPU 0
./gpu_0_training_wandb.sh
```

### Custom Configuration
```bash
# Modify batch size or epochs in config files
vim configs/daytime/daytime_clear.yaml

# Test with memory optimizations
./test_memory_optimizations.sh
```

### Monitoring and Debugging
```bash
# Monitor all training processes
./monitor_training_centralized.sh

# Check specific GPU usage
nvidia-smi -i 0 -l 1

# Debug dataset paths
./debug_paths.sh
```

## 🔍 Dataset Information

### BDD100k Filtered Statistics
| Weather Condition | Dataset Size | Size Category | Batch Size | GPU Assignment |
|-------------------|--------------|---------------|------------|----------------|
| daytime_clear     | 107,439      | xlarge       | 8         | GPU 0         |
| daytime_overcast  | 42,838       | large        | 16        | GPU 1         |
| daytime_partly_cloudy | 20,758   | medium       | 16        | GPU 2         |
| night_clear       | 21,405       | medium       | 16        | GPU 3         |
| daytime_rainy     | 14,729       | small        | 32        | GPU 3         |
| night_rainy       | 4,845        | xsmall       | 32        | GPU 4         |

*Complete statistics available in `datasets/metadata/dataset_statistics.txt`*

## 🛠️ Development

### Code Standards
- **Python**: PEP 8 compliance, type hints, Google-style docstrings
- **Bash**: Error handling, meaningful function names, cleanup patterns  
- **Docker**: Resource limits, GPU isolation, environment variables
- **Git**: Conventional commits, meaningful branch names

### Testing
```bash
# Run integration tests
./test_wandb_training.sh

# Validate memory optimizations  
./test_memory_optimizations.sh

# Check configuration files
python tools/validate_configs.py
```

### Contributing
1. Follow the coding standards defined in `.cursorrules`
2. Test changes with single model before full deployment
3. Update documentation for significant changes
4. Use conventional commit messages

## 📈 Performance Metrics

### Expected Training Times
- **XLarge datasets** (>100k): ~8-12 hours @ 100 epochs
- **Large datasets** (50-100k): ~4-6 hours @ 100 epochs  
- **Medium datasets** (20-50k): ~2-3 hours @ 100 epochs
- **Small datasets** (5-20k): ~1-2 hours @ 100 epochs

### Resource Utilization
- **GPU Memory**: ~20GB per model (RTX 3090)
- **System RAM**: ~60GB total across all containers
- **Storage**: ~500GB for models, logs, and artifacts

## 🚨 Troubleshooting

### Common Issues
1. **OOM Errors**: Reduce batch size in config files
2. **Container Failures**: Check GPU availability with `nvidia-smi`
3. **W&B Connection**: Verify API key with `./setup_wandb.sh`
4. **Dataset Paths**: Run `./debug_paths.sh` to validate

### Memory Optimization
- Monitor with `./monitor_training_centralized.sh`
- Adjust `--shm-size` in Docker commands
- Use `cache=False` for large datasets

## 📝 Documentation

- **[Memory Optimizations](docs/MEMORY_OPTIMIZATIONS_SUMMARY.md)**: Detailed memory management strategies
- **[W&B Integration](docs/WandB_FIX_SUMMARY.md)**: Experiment tracking setup and configuration
- **[Main README](docs/README.md)**: Comprehensive experiment documentation

## 📄 License

This project is part of autonomous driving research and follows academic usage guidelines for the BDD100k dataset.

## 🤝 Acknowledgments

- **Berkeley DeepDrive** for the BDD100k dataset
- **Ultralytics** for the YOLOv8 framework  
- **Weights & Biases** for experiment tracking
- **NVIDIA** for GPU compute resources

---

**🚀 Ready to train weather-aware autonomous driving models? Start with `./quick_start.sh`!**
