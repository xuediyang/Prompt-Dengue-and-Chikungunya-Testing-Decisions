"""从原始CSV及病例Excel依次运行社康01—05，不复用旧评分。"""
from pathlib import Path
import subprocess
import sys
import os
import secrets
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'02_futian_preprocessing';(WORK/'logs').mkdir(exist_ok=True)
secret=ROOT/'.本轮本地复现密钥'
if not secret.exists():
    fd=os.open(secret,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as f:f.write(secrets.token_hex(32))
env=os.environ.copy();env['FUTIAN_HASH_KEY']=secret.read_text().strip()
for stage in range(1,6):
    file=next((WORK/'scripts').glob(f'{stage:02d}_*.py'))
    print('开始',file.name,flush=True)
    with (WORK/'logs'/(file.stem+'.log')).open('w') as f:
        result=subprocess.run([sys.executable,str(file)],env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise SystemExit('社康步骤失败：'+file.name)
    print('完成',file.name,flush=True)
