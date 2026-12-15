import re,pandas as pd,json
from pathlib import Path
here=Path(__file__).resolve().parent
p=here.parent
expr=next(line for line in (p/'study_audit.py').read_text().splitlines() if line.startswith('PATTERN ='))
import ast
pattern=re.compile(ast.literal_eval(ast.parse(expr).body[0].value.args[0]),re.I)
n=pos=hits=hitpos=0
for f in sorted(p.glob("02*/intermediate/03_cleaned/*.parquet")):
 a=pd.read_parquet(f,columns=['合并文本_建模','双热阳性'])
 mask=a.合并文本_建模.fillna('').str.contains(pattern)
 n+=len(a);pos+=int(a.双热阳性.sum());hits+=int(mask.sum());hitpos+=int(a.双热阳性[mask].sum())
assert (n,pos)==(4513018,78)
(here/'community_terms.json').write_text(json.dumps([n,pos,hits,hitpos]))
print(n,pos,hits,hitpos)
