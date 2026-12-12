"""Compare reference, vectorized and threaded implementations using identical draws."""
import argparse
from statistics import median
import json
from time import perf_counter
import numpy as np
from compute import WORKERS, bootstrap, groups, compare

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--draws", type=int, default=10000)
    cli.add_argument("--example", action="store_true")
    opts = cli.parse_args()
    if opts.example:
        from pathlib import Path
        result = compare("radius", 5000, 42)
        Path("static/example.json").write_text(json.dumps({"result":result},indent=2)+"\n")
    a,b = groups("radius")
    trials = {"loop":(1,True), "vector":(1,False), "threaded":(WORKERS,False)}
    runs = {name:[] for name in trials}
    for rep in range(6):
        for name,(workers, reference) in trials.items():
            start = perf_counter()
            values = bootstrap(a,b,opts.draws,42,workers,reference=reference)
            ms = (perf_counter()-start)*1000
            if rep:
                runs[name].append(ms)
            if name=="loop":
                expected=values
            else:
                np.testing.assert_array_equal(values,expected)
    print(json.dumps({"workers":WORKERS,"draws":opts.draws,"seed":42,"identical":True,
                      "median_ms":{k:round(median(v),2) for k,v in runs.items()}},indent=2))

if __name__=="__main__":
    main()
