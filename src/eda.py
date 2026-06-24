
import pandas as pd
import matplotlib.pyplot as plt


NARRATIVE_COL = "Consumer complaint narrative"
PRODUCT_COL = "Product"


def streaming_eda_stats(csv_path: str, chunksize: int = 100_000) -> dict:
    """
    Compute EDA stats on the FULL raw CSV WITHOUT ever loading it
    entirely into memory. Reads the file chunk by chunk and keeps
    only small running totals (counts), which is safe even for a
    multi-GB file with 464K+ rows.

    Returns a dict with:
      - product_counts: Series of complaint counts per product
      - with_narrative / without_narrative: counts
      - word_count_bins: a small histogram-friendly list of word counts
        (sampled, not every single row, to keep memory low)
    """
    product_counts = pd.Series(dtype="int64")
    with_narrative = 0
    without_narrative = 0
    word_count_sample = []  # we'll just sample word counts for the histogram

    reader = pd.read_csv(
        csv_path,
        usecols=[PRODUCT_COL, NARRATIVE_COL],
        chunksize=chunksize,
        low_memory=False,
    )

    for i, chunk in enumerate(reader):
        # running tally of product counts
        chunk_counts = chunk[PRODUCT_COL].value_counts()
        product_counts = product_counts.add(chunk_counts, fill_value=0)

        has_narr = chunk[NARRATIVE_COL].notna()
        with_narrative += has_narr.sum()
        without_narrative += (~has_narr).sum()

        # Sample up to 2000 word counts per chunk (enough for a histogram,
        # avoids storing word counts for all 464K+ rows)
        sample_chunk = chunk[has_narr][NARRATIVE_COL].sample(
            n=min(2000, has_narr.sum()), random_state=42
        ) if has_narr.sum() > 0 else pd.Series(dtype=object)
        word_count_sample.extend(sample_chunk.fillna("").apply(lambda t: len(t.split())).tolist())

        print(f"  ...EDA chunk {i + 1} processed")

    product_counts = product_counts.sort_values(ascending=False).astype(int)

    print("Complaint counts per product (full raw data):")
    print(product_counts)
    print(f"\nComplaints WITH narrative:    {int(with_narrative):,}")
    print(f"Complaints WITHOUT narrative: {int(without_narrative):,}")

    return {
        "product_counts": product_counts,
        "with_narrative": int(with_narrative),
        "without_narrative": int(without_narrative),
        "word_count_sample": word_count_sample,
    }


def plot_streaming_eda(stats: dict, output_dir: str = "data/processed"):
    """
    Create and save the two key EDA plots from streaming_eda_stats() output.
    """
    # Product distribution bar chart
    plt.figure(figsize=(10, 6))
    stats["product_counts"].plot(kind="bar")
    plt.title("Number of Complaints per Product (Full Raw Data)")
    plt.xlabel("Product")
    plt.ylabel("Number of Complaints")
    plt.xticks(rotation=75)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/product_distribution.png")
    print(f"Saved plot to {output_dir}/product_distribution.png")
    plt.close()

    # Narrative word count histogram (from sample)
    word_counts = pd.Series(stats["word_count_sample"])
    plt.figure(figsize=(10, 6))
    plt.hist(word_counts[word_counts < 1000], bins=50)
    plt.title("Distribution of Narrative Word Counts (sampled, <1000 words)")
    plt.xlabel("Word Count")
    plt.ylabel("Number of Complaints (sample)")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/narrative_length.png")
    print(f"Saved plot to {output_dir}/narrative_length.png")
    plt.close()


def product_distribution(df: pd.DataFrame) -> pd.Series:
    """
    Count how many complaints exist per product category.
    """
    counts = df[PRODUCT_COL].value_counts()
    print("Complaint counts per product:")
    print(counts)
    return counts


def plot_product_distribution(df: pd.DataFrame, save_path: str = None):
    """
    Bar chart of complaints per product.
    """
    counts = product_distribution(df)
    plt.figure(figsize=(10, 6))
    counts.plot(kind="bar")
    plt.title("Number of Complaints per Product")
    plt.xlabel("Product")
    plt.ylabel("Number of Complaints")
    plt.xticks(rotation=75)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
    plt.show()


def narrative_word_counts(df: pd.DataFrame) -> pd.Series:
    """
    Calculate the word count of each consumer complaint narrative.
    Rows with no narrative (NaN) get a word count of 0.
    """
    word_counts = df[NARRATIVE_COL].fillna("").apply(lambda text: len(text.split()))
    return word_counts


def plot_narrative_length_distribution(df: pd.DataFrame, save_path: str = None):
    """
    Histogram of narrative word counts (helps spot very short/long entries).
    """
    word_counts = narrative_word_counts(df)
    print("Narrative word count stats:")
    print(word_counts.describe())

    plt.figure(figsize=(10, 6))
    plt.hist(word_counts[word_counts < 1000], bins=50)  # cut off extreme outliers for readability
    plt.title("Distribution of Narrative Word Counts (<1000 words)")
    plt.xlabel("Word Count")
    plt.ylabel("Number of Complaints")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
    plt.show()


def narrative_presence_counts(df: pd.DataFrame) -> dict:
    """
    Count how many complaints have a narrative vs. how many are missing one.
    """
    has_narrative = df[NARRATIVE_COL].notna().sum()
    missing_narrative = df[NARRATIVE_COL].isna().sum()
    result = {
        "with_narrative": int(has_narrative),
        "without_narrative": int(missing_narrative),
    }
    print(f"Complaints WITH narrative:    {result['with_narrative']:,}")
    print(f"Complaints WITHOUT narrative: {result['without_narrative']:,}")
    return result
