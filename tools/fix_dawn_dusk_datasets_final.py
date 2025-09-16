#!/usr/bin/env python3
"""
Fix the dawn/dusk dataset creation with correct weather filters for existing combinations
"""

import os
import json
import yaml
from pathlib import Path
import shutil

def fix_dawn_dusk_combinations():
    """Fix dawn/dusk combination datasets"""
    
    base_dir = Path("/Shoaib/BDD_complete")
    
    # Load training metadata
    with open(base_dir / "bdd100k_labels_images_train.json", 'r') as f:
        train_data = json.load(f)
    
    with open(base_dir / "bdd100k_labels_images_val.json", 'r') as f:
        val_data = json.load(f)
    
    experiment_dir = Path("/Shoaib/Experiment")
    datasets_dir = experiment_dir / "datasets" / "bdd100k_filtered"
    
    # Dawn/dusk combinations that actually exist in the dataset
    dawn_combinations = {
        "dawn_dusk_clear": "clear",
        "dawn_dusk_overcast": "overcast",  
        "dawn_dusk_partly_cloudy": "partly cloudy",
        "dawn_dusk_rainy": "rainy",
        "dawn_dusk_snowy": "snowy",
        "dawn_dusk_foggy": "foggy",
        "dawn_dusk_undefined": "undefined"
    }
    
    for combination, weather_filter in dawn_combinations.items():
        print(f"🔗 Creating linked dataset for {combination}")
        print(f"   Time filter: 'dawn/dusk', Weather filter: '{weather_filter}'")
        
        # Create directory structure
        combo_dir = datasets_dir / combination
        combo_train_images = combo_dir / "images" / "train"
        combo_train_labels = combo_dir / "labels" / "train"
        combo_val_images = combo_dir / "images" / "val"
        combo_val_labels = combo_dir / "labels" / "val"
        
        # Remove existing if present
        if combo_dir.exists():
            shutil.rmtree(combo_dir)
        
        for dir_path in [combo_train_images, combo_train_labels, combo_val_images, combo_val_labels]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Filter and link training data
        train_count = filter_and_link_data(
            train_data, "dawn/dusk", weather_filter, 
            "/Shoaib/BDD_complete/train", combo_train_images, combo_train_labels
        )
        
        # Filter and link validation data
        val_count = filter_and_link_data(
            val_data, "dawn/dusk", weather_filter,
            "/Shoaib/BDD_complete/val", combo_val_images, combo_val_labels
        )
        
        print(f"   ✅ Created: {train_count} train, {val_count} val images")
        
        # Only create config if we have data
        if train_count > 0 or val_count > 0:
            create_yaml(combination, combo_dir, train_count, val_count)
        else:
            print(f"   ⚠️  No data found for {combination} - skipping config creation")

def filter_and_link_data(data, time_filter, weather_filter, source_base, target_images, target_labels):
    """Filter and link data"""
    
    count = 0
    source_base = Path(source_base)
    
    for item in data:
        if 'attributes' not in item:
            continue
            
        attrs = item['attributes']
        timeofday = attrs.get('timeofday', 'undefined')
        weather = attrs.get('weather', 'undefined')
        
        if timeofday == time_filter and weather == weather_filter:
            image_name = item['name']
            base_name = image_name.replace('.jpg', '')
            source_dir = source_base / base_name
            
            if source_dir.exists():
                for file_path in source_dir.iterdir():
                    if file_path.suffix == '.jpg':
                        target_path = target_images / file_path.name
                        if not target_path.exists():
                            target_path.symlink_to(file_path.resolve())
                    elif file_path.suffix == '.txt':
                        target_path = target_labels / file_path.name
                        if not target_path.exists():
                            target_path.symlink_to(file_path.resolve())
                count += 1
    
    return count

def create_yaml(combination, combo_dir, train_count, val_count):
    """Create YAML configuration"""
    
    classes = [
        'pedestrian', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle',
        'traffic light', 'traffic sign', 'other vehicle', 'trailer', 'other person'
    ]
    
    config = {
        'path': str(combo_dir),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(classes),
        'names': classes
    }
    
    with open(combo_dir / "dataset.yaml", 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # Update experiment config
    experiment_dir = Path("/Shoaib/Experiment")
    config_file = experiment_dir / "configs" / "dawn_dusk" / f"{combination}.yaml"
    if config_file.exists():
        with open(config_file, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        print(f"   Updated experiment config: {config_file.name}")

if __name__ == "__main__":
    fix_dawn_dusk_combinations()
