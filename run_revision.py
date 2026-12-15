"""Run only inside a new study tree. Resume from verified, completed stages."""
import os,subprocess,sys,time,json
from pathlib import Path
base=Path(__file__).resolve().parent
os.chdir(base)
import argparse
logs=base/'run_logs'
os.environ.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',TRANSFER_WORKERS='2',SCOPE_WORKERS='2',FOLD_WORKERS='2')
tasks={
'initial':['run_hospital.py','run_community_preprocessing.py','score_new_hospital_on_community.py','03*/00*/01*.py','04*/scripts/01*.py','05*/scripts/01*.py'],
'hospital':['12*/audit.py main','10_tem*/convergence.py','12*/check.py','17*/run.py'],
'local':['03*/02*/01*.py','06*/train.py'],
'joint':['05*/scripts/00*.py'],
'history':['03*/01*/01*.py','04*/scripts/02*.py','04*/scripts/03*.py','04*/scripts/04*.py'],
'benchmark':['07*/scripts/01*.py','study_audit.py','12*/audit.py 2025-08-15','12*/audit.py 2025-09-15'],
'forward':['10_tem*/audit.py','10_tem*/forward.py 10','10_tem*/forward.py 11'],
'pool':['13*/joint.py joint domain','14*/reuse.py'],
'assemble':['05*/scripts/02*.py','05*/scripts/03*.py','06*/evaluate.py','09*/01*.py','10_tem*/ablate.py'],
'checks':['07*/scripts/02*.py','07*/scripts/05*.py','08*/scripts/01*.py','08*/scripts/03*.py','06*/evaluate.py --fixed-xgboost'],
'trees':['14*/evaluate.py','14*/stats.py','15*/burden.py','16*/analyze.py'],
'fusion':['09*/02*.py','09*/03*.py','09*/04*.py'],
'calendarfits':['11*/tree.py','11*/lr.py 3'],
'calendar':['11*/results.py']}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--plan', action='store_true', help='Validate script paths without loading data')
parser.add_argument('stages', nargs='*', help=', '.join(tasks))
options = parser.parse_args()
if not __debug__:
    parser.error("Do not disable study assertions.")
if set(options.stages)-set(tasks):
    parser.error("Unknown stage")
if not options.plan:
    if not (base/'inputs/fixed_folds.parquet').is_file():
        parser.error('Authorized study inputs required. See README.md.')
    logs.mkdir(exist_ok=True)
for segment in options.stages or list(tasks):
 for spec in tasks[segment]:
  pattern,*args=spec.split()
  path,=base.glob(pattern)
  if options.plan:
   print(segment,spec,path.relative_to(base))
   continue
  name=segment+'_'+path.stem+'_'+'_'.join(args)
  done=logs/(name+'.json')
  if done.exists():continue
  ts=time.time()
  print(time.ctime(),name,flush=True)
  with (logs/(name+'.log')).open('a') as saved:
   rc=subprocess.call([sys.executable,'-u',str(path),*args],stdout=saved,stderr=subprocess.STDOUT)
  if rc:raise SystemExit('Failed '+name)
  done.write_text(json.dumps(dict(command=spec,seconds=time.time()-ts,finished=time.ctime()),indent=2))
