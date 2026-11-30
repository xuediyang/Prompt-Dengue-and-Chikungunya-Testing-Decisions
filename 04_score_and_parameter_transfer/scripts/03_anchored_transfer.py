"""在医院6019个参数坐标内微调，惩罚偏离医院系数，截距自由。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transfer_core import run_experiment
if __name__=='__main__':run_experiment('anchored')
