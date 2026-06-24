

import sys
import os

# Allow importing from src/ when running this script directly
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_and_filter_complaints
from src.preprocessing import TARGET_PRODUCTS, clean_dataframe_narratives
from src.eda import streaming_eda_stats, plot_streaming_eda


RAW_DATA_PATH = "data/raw/complaints.csv"        
OUTPUT_PATH = "data/filtered_complaints.csv"


CHUNK_SIZE = 100_000


def main():
    # 1. EDA on the FULL raw data, memory-safe (streams the file, never
    #    loads it all into memory at once).
    print("Step 1: Running EDA on full raw dataset (streaming)...")
    stats = streaming_eda_stats(RAW_DATA_PATH, chunksize=CHUNK_SIZE)
    plot_streaming_eda(stats, output_dir="data/processed")

    # 2. Load + filter in a SECOND memory-safe pass (avoids ever holding
    #    the full multi-GB raw file in memory — fixes "out of memory" errors).
    print("\nStep 2: Loading + filtering to target products...")
    df_filtered = load_and_filter_complaints(
        RAW_DATA_PATH,
        target_products=TARGET_PRODUCTS,
        chunksize=CHUNK_SIZE,
    )

    print("\nComplaint counts per product category (after filtering):")
    print(df_filtered["product_category"].value_counts())

    # 3. Clean text
    df_clean = clean_dataframe_narratives(df_filtered)

    # 4. Save result
    df_clean.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved cleaned & filtered dataset to: {OUTPUT_PATH}")
    print(df_clean[["product_category", "cleaned_narrative"]].head())


if __name__ == "__main__":
    main()
