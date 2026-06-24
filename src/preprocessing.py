"""

Functions to filter and clean the complaints dataset before it goes
into the RAG pipeline.
"""

import re
import pandas as pd


NARRATIVE_COL = "Consumer complaint narrative"
PRODUCT_COL = "Product"

# The four products this project cares about.
# NOTE: CFPB raw data sometimes uses slightly different names
# (e.g. "Credit card or prepaid card"). Adjust this mapping after
# you look at df["Product"].unique() in your own data.
TARGET_PRODUCTS = {
    "Credit card": "Credit Card",
    "Credit card or prepaid card": "Credit Card",
    "Payday loan, title loan, or personal loan": "Personal Loan",
    "Consumer Loan": "Personal Loan",
    "Checking or savings account": "Savings Account",
    "Bank account or service": "Savings Account",
    "Money transfer, virtual currency, or money service": "Money Transfer",
    "Money transfers": "Money Transfer",
}

# Common boilerplate phrases consumers often start complaints with.
# Add more here as you discover them in your own data.
BOILERPLATE_PATTERNS = [
    r"i am writing to file a complaint",
    r"i am writing this complaint",
    r"to whom it may concern",
    r"this is a complaint against",
]


def filter_products_and_narratives(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only rows that:
      1. Belong to one of the 4 target products.
      2. Have a non-empty consumer narrative.

    Returns a NEW DataFrame with a clean "product_category" column.
    """
    df = df.copy()

    # Map raw product names -> our 4 standard categories
    df["product_category"] = df[PRODUCT_COL].map(TARGET_PRODUCTS)

    before = len(df)
    df = df[df["product_category"].notna()]
    df = df[df[NARRATIVE_COL].notna()]
    df = df[df[NARRATIVE_COL].str.strip() != ""]
    after = len(df)

    print(f"Filtered from {before:,} rows down to {after:,} rows.")
    return df.reset_index(drop=True)


def clean_text(text: str) -> str:
    """
    Clean a single narrative string:
      - lowercase
      - remove boilerplate opening phrases
      - remove special characters (keep letters, numbers, basic punctuation)
      - collapse extra whitespace

    This is a PURE function (no side effects) -> very easy to unit test.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove boilerplate phrases
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, "", text)

    # Remove anything that's not a letter, number, space, or basic punctuation
    text = re.sub(r"[^a-z0-9\s\.\,\?\!\'\-]", " ", text)

    # Collapse multiple spaces/newlines into one space
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_dataframe_narratives(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply clean_text() to the whole narrative column and store the
    result in a new "cleaned_narrative" column.
    """
    df = df.copy()
    df["cleaned_narrative"] = df[NARRATIVE_COL].apply(clean_text)
    return df
