from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'09_fusion_and_sensitivity_analyses'),str(root/'03_futian_baselines/00_shared_cohort_and_folds')]
from weighted_lr import fit,score
from analysis_core import FEATURES,COMMON
