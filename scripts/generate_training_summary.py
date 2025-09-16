#!/usr/bin/env python3
"""
Model evaluation and comparison script for BDD100k combination models
"""

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json

def collect_training_results():
    """Collect training results from all models"""
    
    base_dir = Path("/Shoaib/Experiment/models")
    results = []
    
    for time_cat in ['dawn_dusk', 'daytime', 'night']:
        time_cat_dir = base_dir / time_cat
        if not time_cat_dir.exists():
            continue
            
        for model_dir in time_cat_dir.glob('*/'):
            combination = model_dir.name
            
            # Look for results.csv or similar metrics files
            results_file = model_dir / 'training' / 'results.csv'
            if results_file.exists():
                try:
                    df = pd.read_csv(results_file)
                    if not df.empty:
                        final_metrics = df.iloc[-1].to_dict()
                        final_metrics['combination'] = combination
                        final_metrics['time_category'] = time_cat
                        results.append(final_metrics)
                except Exception as e:
                    print(f"Error reading {results_file}: {e}")
    
    return pd.DataFrame(results)

def generate_comparison_plots(results_df):
    """Generate comparison plots"""
    
    if results_df.empty:
        print("No results found to plot")
        return
    
    # Create plots directory
    plots_dir = Path("/Shoaib/Experiment/results/comparison_plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot mAP comparison by time category
    plt.figure(figsize=(15, 10))
    
    colors = {'dawn_dusk': 'orange', 'daytime': 'blue', 'night': 'purple'}
    
    for time_cat in results_df['time_category'].unique():
        cat_data = results_df[results_df['time_category'] == time_cat]
        plt.scatter(range(len(cat_data)), cat_data.get('metrics/mAP50(B)', cat_data.get('mAP50', 0)), 
                   label=f'{time_cat}', s=120, alpha=0.7, color=colors.get(time_cat, 'gray'))
        
        # Add combination labels
        for idx, (_, row) in enumerate(cat_data.iterrows()):
            weather = row['combination'].split('_', 2)[-1] if '_' in row['combination'] else row['combination']
            plt.annotate(weather, 
                        (idx, row.get('metrics/mAP50(B)', row.get('mAP50', 0))),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, alpha=0.8)
    
    plt.xlabel('Model Index')
    plt.ylabel('mAP@0.5')
    plt.title('Model Performance Comparison by Time Category')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / 'map_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to: {plots_dir}")

def main():
    """Main evaluation function"""
    
    print("Collecting training results...")
    results_df = collect_training_results()
    
    if not results_df.empty:
        print(f"Found results for {len(results_df)} models")
        
        # Save results summary
        results_dir = Path("/Shoaib/Experiment/results")
        results_dir.mkdir(exist_ok=True)
        summary_file = results_dir / "training_summary.csv"
        results_df.to_csv(summary_file, index=False)
        print(f"Summary saved to: {summary_file}")
        
        # Generate comparison plots
        generate_comparison_plots(results_df)
        
        # Print top performers
        map_col = 'metrics/mAP50(B)' if 'metrics/mAP50(B)' in results_df.columns else 'mAP50'
        if map_col in results_df.columns:
            print("\nTop 5 performing models:")
            top_models = results_df.nlargest(5, map_col)[['combination', 'time_category', map_col]]
            print(top_models.to_string(index=False))
    else:
        print("No training results found. Make sure training has completed.")

if __name__ == "__main__":
    main()
