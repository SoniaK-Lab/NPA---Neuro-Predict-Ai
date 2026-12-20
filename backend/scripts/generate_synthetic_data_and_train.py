"""Generate clearly labeled synthetic demonstration data.

This utility intentionally does not train or activate model checkpoints.
Synthetic labels are generated from hand-authored distributions and are not
evidence of clinical performance.
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("neuropredict.synthetic")


def generate_synthetic_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic medical data that mimics real clinical patterns
    
    Args:
        n_samples: Number of samples to generate
        seed: Random seed for reproducibility
        
    Returns:
        DataFrame with synthetic medical data
    """
    np.random.seed(seed)
    logger.info(f"Generating {n_samples} synthetic samples...")
    
    data = []
    
    for i in range(n_samples):
        # Determine disease status first
        disease_prob = np.random.random()
        if disease_prob < 0.3:  # 30% Alzheimer's
            diagnosis = 'Alzheimer'
            # Alzheimer's patterns
            age = np.random.normal(75, 8)  # Older population
            mmse = np.random.normal(20, 4)  # Lower cognitive scores
            moca = np.random.normal(18, 4)
            memory_score = np.random.normal(35, 10)
            amyloid_beta = np.random.normal(650, 100)  # Higher amyloid
            tau_protein = np.random.normal(350, 80)  # Higher tau
            dopamine = np.random.normal(90, 15)  # Normal dopamine
            hippocampal_volume = np.random.normal(2500, 400)  # Reduced volume
            cortical_thickness = np.random.normal(2.0, 0.3)  # Thinner cortex
        elif disease_prob < 0.5:  # 20% Parkinson's
            diagnosis = 'Parkinson'
            # Parkinson's patterns
            age = np.random.normal(70, 7)
            mmse = np.random.normal(26, 3)  # Better cognitive scores
            moca = np.random.normal(24, 3)
            memory_score = np.random.normal(55, 12)
            amyloid_beta = np.random.normal(550, 80)
            tau_protein = np.random.normal(220, 60)
            dopamine = np.random.normal(60, 20)  # Lower dopamine
            hippocampal_volume = np.random.normal(3200, 500)
            cortical_thickness = np.random.normal(2.4, 0.3)
        else:  # 50% Normal
            diagnosis = 'Normal'
            # Normal patterns
            age = np.random.normal(65, 10)
            mmse = np.random.normal(28, 2)  # Higher cognitive scores
            moca = np.random.normal(26, 2)
            memory_score = np.random.normal(75, 10)
            amyloid_beta = np.random.normal(500, 80)
            tau_protein = np.random.normal(180, 50)
            dopamine = np.random.normal(110, 15)  # Normal dopamine
            hippocampal_volume = np.random.normal(3800, 500)
            cortical_thickness = np.random.normal(2.6, 0.3)
        
        # Clip values to realistic ranges
        age = max(50, min(95, age))
        mmse = max(0, min(30, mmse))
        moca = max(0, min(30, moca))
        memory_score = max(0, min(100, memory_score))
        amyloid_beta = max(200, min(1000, amyloid_beta))
        tau_protein = max(50, min(600, tau_protein))
        dopamine = max(30, min(150, dopamine))
        hippocampal_volume = max(1500, min(5000, hippocampal_volume))
        cortical_thickness = max(1.5, min(3.5, cortical_thickness))
        
        # Other features
        gender = np.random.choice(['Male', 'Female'])
        education_years = np.random.choice([8, 12, 14, 16, 18, 20], p=[0.1, 0.2, 0.15, 0.25, 0.2, 0.1])
        attention_score = np.random.normal(65 if diagnosis == 'Normal' else 50, 12)
        executive_function_score = np.random.normal(68 if diagnosis == 'Normal' else 48, 12)
        apoe_e4_status = np.random.choice([0, 1], p=[0.7, 0.3])  # 30% have APOE-e4
        
        # MRI features
        ventricular_volume = np.random.normal(35000, 8000)
        white_matter_hyperintensities = np.random.exponential(2) if diagnosis != 'Normal' else np.random.exponential(1)
        white_matter_hyperintensities = min(10, white_matter_hyperintensities)
        brain_volume_total = np.random.normal(1200000, 100000)
        
        # Clip additional features
        attention_score = max(0, min(100, attention_score))
        executive_function_score = max(0, min(100, executive_function_score))
        ventricular_volume = max(20000, min(70000, ventricular_volume))
        brain_volume_total = max(900000, min(1500000, brain_volume_total))
        
        data.append({
            'age': age,
            'gender': gender,
            'education_years': education_years,
            'mmse_score': mmse,
            'moca_score': moca,
            'memory_score': memory_score,
            'attention_score': attention_score,
            'executive_function_score': executive_function_score,
            'amyloid_beta': amyloid_beta,
            'tau_protein': tau_protein,
            'dopamine_level': dopamine,
            'apoe_e4_status': apoe_e4_status,
            'hippocampal_volume': hippocampal_volume,
            'cortical_thickness': cortical_thickness,
            'ventricular_volume': ventricular_volume,
            'white_matter_hyperintensities': white_matter_hyperintensities,
            'brain_volume_total': brain_volume_total,
            'diagnosis': diagnosis
        })
    
    df = pd.DataFrame(data)
    logger.info(f"Generated {len(df)} samples")
    logger.info(f"Diagnosis distribution:\n{df['diagnosis'].value_counts()}")
    
    return df



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="data/synthetic")
    args = parser.parse_args()
    if args.samples < 30:
        parser.error("--samples must be at least 30")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_data(n_samples=args.samples, seed=args.seed)
    output_path = output_dir / "synthetic_dataset.csv"
    df.to_csv(output_path, index=False)
    logger.warning(
        "Wrote synthetic demonstration data to %s. This file must not be used "
        "for clinical validation, performance claims, or checkpoint activation.",
        output_path,
    )


if __name__ == "__main__":
    main()
