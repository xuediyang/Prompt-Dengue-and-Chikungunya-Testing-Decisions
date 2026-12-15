"""从原始CSV及病例Excel依次运行社康01—05，不复用旧评分。"""
from pathlib import Path
import subprocess
import sys
import os
import secrets
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'02_futian_preprocessing';(WORK/'logs').mkdir(exist_ok=True)
env=os.environ.copy()
env.setdefault('FUTIAN_HASH_KEY',secrets.token_hex(32))
for stage in range(1,6):
    file=next((WORK/'scripts').glob(f'{stage:02d}_*.py'))
    print('开始',file.name,flush=True)
    with (WORK/'logs'/(file.stem+'.log')).open('w') as f:
        result=subprocess.run([sys.executable,str(file)],env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise SystemExit('社康步骤失败：'+file.name)
    print('完成',file.name,flush=True)
