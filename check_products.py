

import pandas as pd

RAW_DATA_PATH = "data/raw/complaints.csv"  

unique_products = set()

# Read only the "Product" column, in chunks, so we never load the
# whole multi-GB file into memory just to check unique values.
reader = pd.read_csv(RAW_DATA_PATH, usecols=["Product"], chunksize=100_000)

for chunk in reader:
    unique_products.update(chunk["Product"].dropna().unique())

print("Unique values found in the 'Product' column:\n")
for p in sorted(unique_products):
    print(f"  - {p}")