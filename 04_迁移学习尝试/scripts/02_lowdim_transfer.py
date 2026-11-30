"""医院评分offset加少量临床修正项；按固定五折完成训练与评价。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transfer_core import run_experiment
if __name__=='__main__':run_experiment('lowdim')
