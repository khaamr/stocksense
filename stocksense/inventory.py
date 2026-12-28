from pathlib import Path
import json
import subprocess

import numpy as np

root = Path(__file__).resolve().parents[1]


def compile_simulator():
    output = root / "build" / "replenishment"
    output.parent.mkdir(exist_ok=True)
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra",
                    str(root / "cpp/replenishment.cpp"), "-o", str(output)], check=True)
    return output


def evaluate(executable, order, demand, under, over):
    payload = "\n".join(f"{q:.10g} {d:.10g}" for q, d in zip(order, demand))
    result = subprocess.run([str(executable), str(under), str(over)],
                            input=payload, text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def reference(order, demand, under, over):
    q, d = np.asarray(order), np.asarray(demand)
    shortage = np.maximum(d - q, 0).sum()
    excess = np.maximum(q - d, 0).sum()
    return {"rows": len(d), "fill_rate": 1 - shortage / d.sum() if d.sum() else 1,
            "shortage": shortage, "excess": excess,
            "mean_cost": (under * shortage + over * excess) / len(d)}
