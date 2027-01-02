import pandas as pd
def bin_transform(df, cols, bins, labels):
    df_copy = df.copy()

    if not cols:
        raise ValueError()
    if not len(cols) == len(bins) == len(labels):
        raise ValueError()
    
    else:
        for i,col in enumerate(cols):
            if col not in df_copy.columns:
                raise ValueError()
            elif not pd.api.types.is_numeric_dtype(df_copy[col]):
                raise TypeError()
            elif len(labels[i]) != len(bins[i])-1:
                raise ValueError()
            else:
                df_copy[col] = pd.cut(
                    df_copy[col],
                    bins = bins[i],
                    labels = labels[i]
            )
        return df_copy