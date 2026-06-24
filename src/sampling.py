"""

Create a stratified sample of the cleaned complaints dataset so Task 2
(chunking + embedding) runs in reasonable time on a laptop.

"Stratified" means: each product category is represented in the
sample roughly proportional to its share in the full dataset.
"""

import pandas as pd


def stratified_sample(
    df: pd.DataFrame,
    category_col: str = "product_category",
    total_size: int = 12000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Take a stratified sample of `total_size` rows from df, keeping
    the proportion of each category the same as in the full dataset.

    Example: if Credit Card is 40% of df, it will be ~40% of the sample.
    """
    # How many rows to take from each category (proportional)
    category_counts = df[category_col].value_counts(normalize=True)
    sample_parts = []

    for category, proportion in category_counts.items():
        n_rows = int(round(proportion * total_size))
        category_df = df[df[category_col] == category]
        # don't ask for more rows than exist in that category
        n_rows = min(n_rows, len(category_df))
        sampled = category_df.sample(n=n_rows, random_state=random_state)
        sample_parts.append(sampled)

    result = pd.concat(sample_parts).sample(frac=1, random_state=random_state)  # shuffle
    result = result.reset_index(drop=True)

    print(f"Created stratified sample of {len(result):,} rows.")
    print(result[category_col].value_counts())
    return result
