#!/usr/bin/env python3
"""
Create linked BDD100k datasets for each time/weather combination using symbolic links
This approach saves disk space while still creating proper YOLO datasets
"""

import os
import json
import yaml
from pathlib import Path

def load_bdd_metadata():
    """Load BDD100k metadata from JSON files"""
    
    base_dir = Path("/Shoaib/BDD_complete")
    
    print("📚 Loading BDD100k metadata...")
    
    # Load training metadata
    train_file = base_dir / "bdd100k_labels_images_train.json"
    val_file = base_dir / "bdd100k_labels_images_val.json"
    
    with open(train_file, 'r') as f:
        train_data = json.load(f)
    
    with open(val_file, 'r') as f:
        val_data = json.load(f)
    
    print(f"  Loaded {len(train_data)} training images")
    print(f"  Loaded {len(val_data)} validation images")
    
    return train_data, val_data

def create_combination_datasets(train_data, val_data):
    """Create linked datasets for each time/weather combination"""
    
    experiment_dir = Path("/Shoaib/Experiment")
    datasets_dir = experiment_dir / "datasets" / "bdd100k_filtered"
    
    # Create base directory structure
    datasets_dir.mkdir(parents=True, exist_ok=True)
    
    # Define combinations we want to create
    combinations = [
        "night_clear", "daytime_clear", "daytime_overcast", "daytime_undefined", 
        "daytime_partly_cloudy", "daytime_snowy", "daytime_rainy", "night_snowy", 
        "night_rainy", "dawn_dusk_clear", "dawn_dusk_overcast", "dawn_dusk_partly_cloudy",
        "dawn_dusk_undefined", "dawn_dusk_snowy", "night_undefined", "dawn_dusk_rainy"
    ]
    
    # Process each combination
    for combination in combinations:
        time_part, weather_part = combination.split('_', 1)
        
        # Map time_part to proper values
        if time_part == 'dawn':
            time_filter = 'dawn/dusk'
        else:
            time_filter = time_part
        
        weather_filter = weather_part.replace('_', ' ')
        
        print(f"\n🔗 Creating linked dataset for {combination}")
        print(f"   Time filter: '{time_filter}', Weather filter: '{weather_filter}'")
        
        # Create directory structure for this combination
        combo_dir = datasets_dir / combination
        combo_train_images = combo_dir / "images" / "train"
        combo_train_labels = combo_dir / "labels" / "train"
        combo_val_images = combo_dir / "images" / "val"
        combo_val_labels = combo_dir / "labels" / "val"
        
        # Remove existing directories if they exist
        if combo_dir.exists():
            import shutil
            shutil.rmtree(combo_dir)
        
        for dir_path in [combo_train_images, combo_train_labels, combo_val_images, combo_val_labels]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Filter and link training data
        train_count = filter_and_link_data(
            train_data, time_filter, weather_filter, 
            "/Shoaib/BDD_complete/train", combo_train_images, combo_train_labels
        )
        
        # Filter and link validation data
        val_count = filter_and_link_data(
            val_data, time_filter, weather_filter,
            "/Shoaib/BDD_complete/val", combo_val_images, combo_val_labels
        )
        
        print(f"   ✅ Created: {train_count} train, {val_count} val images")
        
        # Create YAML configuration for this combination
        create_combination_yaml(combination, combo_dir, train_count, val_count)
    
    print(f"\n🎉 Created {len(combinations)} linked datasets!")

def filter_and_link_data(data, time_filter, weather_filter, source_base, target_images, target_labels):
    """Filter data and create symbolic links to matching images/labels"""
    
    count = 0
    source_base = Path(source_base)
    
    for item in data:
        if 'attributes' not in item:
            continue
            
        attrs = item['attributes']
        timeofday = attrs.get('timeofday', 'undefined')
        weather = attrs.get('weather', 'undefined')
        
        # Check if this item matches our filters
        if timeofday == time_filter and weather == weather_filter:
            image_name = item['name']
            
            # The image name format is like "0001542f-5ce3cf52.jpg"
            # But the actual files are in subdirectories like "0001542f-5ce3cf52/"
            # with numbered files like "0001542f-5ce3cf52-0000001.jpg"
            
            base_name = image_name.replace('.jpg', '')
            source_dir = source_base / base_name
            
            if source_dir.exists():
                # Create symbolic links for all images and labels from this directory
                for file_path in source_dir.iterdir():
                    if file_path.suffix == '.jpg':
                        # Link image
                        target_path = target_images / file_path.name
                        if not target_path.exists():
                            target_path.symlink_to(file_path.resolve())
                    elif file_path.suffix == '.txt':
                        # Link label
                        target_path = target_labels / file_path.name
                        if not target_path.exists():
                            target_path.symlink_to(file_path.resolve())
                        count += 1  # Count by label files
    
    return count

def create_combination_yaml(combination, combo_dir, train_count, val_count):
    """Create YAML configuration for a specific combination"""
    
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
    
    # Save configuration
    config_file = combo_dir / "dataset.yaml"
    with open(config_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # Create info file
    info_file = combo_dir / "info.txt"
    with open(info_file, 'w') as f:
        f.write(f"BDD100k Filtered Dataset: {combination}\n")
        f.write(f"Training images: {train_count}\n")
        f.write(f"Validation images: {val_count}\n")
        f.write(f"Total images: {train_count + val_count}\n")
        f.write(f"Classes: {len(classes)}\n")
        f.write(f"Note: Uses symbolic links to save disk space\n")

def update_experiment_configs():
    """Update experiment configs to point to filtered datasets"""
    
    print("\n🔧 Updating experiment configurations...")
    
    experiment_dir = Path("/Shoaib/Experiment")
    configs_dir = experiment_dir / "configs"
    datasets_dir = experiment_dir / "datasets" / "bdd100k_filtered"
    
    updated_count = 0
    
    for time_category in ['dawn_dusk', 'daytime', 'night']:
        category_dir = configs_dir / time_category
        
        if not category_dir.exists():
            continue
            
        for config_file in category_dir.glob("*.yaml"):
            combination = config_file.stem  # e.g., "night_clear"
            filtered_dataset = datasets_dir / combination / "dataset.yaml"
            
            if filtered_dataset.exists():
                # Update the config to point to filtered dataset
                with open(filtered_dataset, 'r') as f:
                    filtered_config = yaml.safe_load(f)
                
                with open(config_file, 'w') as f:
                    yaml.dump(filtered_config, f, default_flow_style=False)
                
                print(f"  Updated: {config_file.name}")
                updated_count += 1
    
    print(f"✅ Updated {updated_count} experiment configurations")

def main():
    """Main function"""
    
    print("🚀 Creating Linked BDD100k Datasets for YOLO Training")
    print("=" * 55)
    print("Using symbolic links to save disk space!")
    print()
    
    # Load metadata
    train_data, val_data = load_bdd_metadata()
    
    # Create filtered datasets
    create_combination_datasets(train_data, val_data)
    
    # Update experiment configurations
    update_experiment_configs()
    
    print("\n" + "=" * 55)
    print("🎉 Linked datasets created successfully!")
    print()
    print("Each combination now has its own dataset with:")
    print("  - Only images matching the time/weather condition")
    print("  - Proper YOLO format (images/ and labels/ directories)")
    print("  - Symbolic links (saves disk space)")
    print("  - Individual dataset.yaml configuration")
    print("  - Updated experiment configurations")
    print()
    print("Ready for training with proper data filtering!")

if __name__ == "__main__":
    main()
