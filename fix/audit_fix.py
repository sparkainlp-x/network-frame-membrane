# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from netfix import run_set
out={}
for name,seeds in [('I',range(2026124010,2026124018)),('J',range(2026224010,2026224018))]:
    v=run_set(list(seeds)); out[name]=v
    print(name, f"{v['score']}/16", {k:round(x,4) if isinstance(x,float) else x for k,x in v.items() if k!='checks'})
    print(' checks', ''.join('1' if c else '0' for c in v['checks']))
json.dump(out, open(os.path.join(os.path.dirname(__file__),'results_fix.json'),'w'), indent=1)
