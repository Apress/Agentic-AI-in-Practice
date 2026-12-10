# causal_features.py
import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc

def causal_features(df: pd.DataFrame, label: str,
                    alpha: float = 0.01,
                    sample: int = 20_000) -> list[str]:
    """Return features adjacent to `label` in the PC skeleton.
    Features must be numeric; drop identifiers (IPs, ports,
    timestamps) first, or the graph will learn the capture."""
    d = df.sample(min(sample, len(df)), random_state=0)
    d = d.loc[:, d.std() > 0]               # drop constants
    cols = list(d.columns)
    x = ((d - d.mean()) / d.std()).to_numpy(dtype=float)
    cg = pc(x, alpha, "fisherz", show_progress=False)
    g = cg.G.graph                          # endpoint matrix
    y = cols.index(label)
    return [cols[j] for j in range(len(cols))
            if j != y and (g[y, j] != 0 or g[j, y] != 0)]
