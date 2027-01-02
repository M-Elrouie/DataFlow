from dataflow.transformation.numerical_transformations.sqrt_transform import sqrt_transform
from dataflow.transformation.numerical_transformations.log_transform import log_transform
from dataflow.transformation.numerical_transformations.bin_transform import bin_transform


def numerical_orchestrator(df, sqrt=None, log=None, binning=None):
    if sqrt is not None:
        df = sqrt_transform(
            df,
            sqrt["cols"],
            coerce=sqrt.get("coerce", False)
        )

    if log is not None:
        df = log_transform(
            df,
            log["cols"],
            coerce=log.get("coerce", False)
        )

    if binning is not None:
        df = bin_transform(
            df,
            binning["cols"],
            binning["bins"],
            binning["labels"]
        )

    return df