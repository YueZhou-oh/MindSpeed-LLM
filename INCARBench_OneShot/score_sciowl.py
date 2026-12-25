"""Rescore SciOWL one-shot generations without launching inference."""
import argparse
from pathlib import Path
import incar_pcl as api

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--limit",type=int,default=0)
p.add_argument("--model",default="SciOWL-Instruct-DPO-30B-A3B-ep8")
a=p.parse_args()
if a.limit<0:
    p.error("Use a positive pilot size or 0 for all 192 cases.")
tasks,refs=api.dataset()
t="incar_generation"
qs=tasks[t][:a.limit or None]
lookup={q['id']:q['fingerprint'] for q in qs}
answers={}
for row in api.readrows(a.out/"incar_generation_raw.jsonl"):
    uid=row['id']
    if row['task']!=t or uid in answers or lookup.get(uid)!=row["fingerprint"]:
        raise ValueError("Duplicate, out of scope or wrong prompt variant: "+uid)
    answers[uid]=row
report=api.score(a.out,a.model,t,qs,refs,answers)
api.csvfile(a.out/"metrics.csv",[report])
print(api.js(report))
