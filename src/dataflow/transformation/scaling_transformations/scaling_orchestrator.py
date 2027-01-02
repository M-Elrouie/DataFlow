from dataflow.transformation.scaling_transformations.robust_scaler import robust_scaling
from dataflow.transformation.scaling_transformations.standard_scaler import standard_scaling
from dataflow.transformation.scaling_transformations.minmax_scaler import minmax_scaling

def scaling_orchestrator(df, standard=None, minmax=None, robust=None):
    if standard is not None:
        df = standard_scaling(df,standard)    
    if minmax is not None:
        df = minmax_scaling(df,minmax)
    if robust is not None:
        df = robust_scaling(df,robust)

    return df