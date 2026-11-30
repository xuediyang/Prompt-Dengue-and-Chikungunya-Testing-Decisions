"""依序运行医院14个独立程序；每步独立日志，失败即停，不静默继续。"""
from pathlib import Path
import subprocess
import sys
import json
import time

ROOT=Path(__file__).resolve().parent/'01_hospital_training'
(ROOT/'logs').mkdir(exist_ok=True)
receipt=[]
for file in sorted((ROOT/'scripts').glob('[0-9][0-9]_*.py')):
    start=time.time()
    print('开始',file.name,flush=True)
    with (ROOT/'logs'/(file.stem+'.log')).open('w') as log:
        process=subprocess.run([sys.executable,str(file)],stdout=log,stderr=subprocess.STDOUT)
    receipt.append({'程序':file.name,'退出码':process.returncode,'耗时秒':round(time.time()-start,2)})
    (ROOT/'运行记录.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
    if process.returncode:raise SystemExit('步骤失败：'+file.name+'；请查看该步日志')
    print('完成',file.name,flush=True)
