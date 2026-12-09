"""
Here flags for main.py are defined.
"""

# Analysis mode
def get_analysis_df(df, mode="external"):
    if mode == "external":
        return df[~df["is_brand"]].copy()
    elif mode == "brand":
        return df[df["is_brand"]].copy()
    elif mode == "full":
        return df.copy()
    else:
        raise ValueError("Invalid ANALYSIS_MODE")
