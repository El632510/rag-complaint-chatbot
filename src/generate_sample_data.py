"""
Generate a realistic, synthetic consumer-complaint dataset.

The production version of this project expects the real CFPB Consumer
Complaint Database (https://www.consumerfinance.gov/data-research/consumer-complaints/),
which is far too large to ship inside this repository and requires a live
download from consumerfinance.gov. To keep the project fully runnable
out-of-the-box (for grading, demos, and CI), this script synthesizes a
structurally identical sample: same column schema, same five target
products, and realistic free-text narratives built from varied templates.

Usage:
    python -m src.generate_sample_data --n-rows 2000

Replace data/raw/complaints.csv with the real CFPB export at any time;
every downstream script (preprocessing, chunking, embeddings, vector store)
consumes the same schema and requires no code changes.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from src.config import CONFIG, RAW_COMPLAINTS_FILE

# ---------------------------------------------------------------------------
# Vocabulary banks used to synthesize varied, realistic narratives per product
# ---------------------------------------------------------------------------

_COMPANIES = [
    "Horizon Financial Corp", "BlueRiver Bank", "Summit Credit Union",
    "Pinnacle Capital", "NorthStar Lending", "Clearwater Bank",
    "Meridian Financial Services", "Cascade Credit Union", "Union Trust Bank",
    "Evergreen Finance",
]

_STATES = ["CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA", "NC", "MI", "AZ", "WA"]

_ISSUE_BANK = {
    "Credit card": [
        "Billing dispute", "Problem with a purchase shown on statement",
        "Closing/cancelling account", "Fraudulent charges",
        "Trouble using the card", "Late fee charged incorrectly",
    ],
    "Personal loan": [
        "Struggling to repay your loan", "Problem with the payoff process",
        "Charged fees I didn't expect", "Denied a loan modification",
        "Applied for a loan but never received money",
    ],
    "Buy Now, Pay Later (BNPL)": [
        "Payment plan not as advertised", "Refund not processed after return",
        "Charged for an item I returned", "Unexpected late fee",
        "Difficulty cancelling a payment plan",
    ],
    "Savings account": [
        "Unexpected or unauthorized fees", "Problem with a lender or other company charging your account",
        "Account opened without my consent", "Trouble accessing funds",
        "Deposit not credited on time",
    ],
    "Money transfer, virtual currency, or money service": [
        "Money was not available when promised", "Fraudulent or scam transfer",
        "Wrong amount taken from account", "Transfer never arrived",
        "Trouble with the refund of a failed transfer",
    ],
}

_NARRATIVE_TEMPLATES = [
    "I contacted {company} on {date} regarding my {product} account. {issue_detail} "
    "I have called customer service {n} times and each representative gives a different "
    "answer. This has caused significant stress and financial hardship. I am requesting "
    "a full investigation and resolution as soon as possible.",

    "On {date}, I noticed an issue with my {product} through {company}. {issue_detail} "
    "Despite submitting a written complaint and providing documentation, the company has "
    "not resolved this after {n} weeks. I would like this corrected and any fees refunded.",

    "My experience with {company} has been frustrating. {issue_detail} I opened this "
    "{product} account expecting transparent terms, but instead I was charged fees that "
    "were never disclosed. I have disputed this {n} separate times without success.",

    "{issue_detail} This happened with my {product} account at {company}. I believe this "
    "violates fair lending and consumer protection practices. I am attaching supporting "
    "documents and would like a formal review of my case.",

    "I am filing this complaint against {company} because of ongoing problems with my "
    "{product}. {issue_detail} I have spent over {n} hours on the phone trying to resolve "
    "this, with no success. I am seeking a refund and written confirmation of correction.",
]

_ISSUE_DETAIL_BANK = [
    "I was charged a fee that was never explained to me at account opening.",
    "A transaction I did not authorize appeared on my statement.",
    "My payment was applied late even though I paid on time.",
    "The company closed my account without any prior notice.",
    "I was promised a refund that never arrived.",
    "Customer service representatives gave me conflicting information.",
    "I was denied a modification despite meeting all stated requirements.",
    "Funds I transferred never reached the recipient.",
    "My dispute was closed without any explanation.",
    "The terms of my agreement were changed without informing me.",
]


def _synthesize_narrative(product: str, rng: random.Random) -> str:
    """Build one realistic free-text complaint narrative for a given product."""
    template = rng.choice(_NARRATIVE_TEMPLATES)
    company = rng.choice(_COMPANIES)
    issue_detail = rng.choice(_ISSUE_DETAIL_BANK)
    n = rng.randint(2, 12)
    date = pd.Timestamp("2023-01-01") + pd.Timedelta(days=rng.randint(0, 700))
    return template.format(
        company=company,
        product=product.lower(),
        issue_detail=issue_detail,
        n=n,
        date=date.strftime("%B %Y"),
    )


def generate_sample_dataset(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Create a synthetic complaint dataset matching the CFPB schema.

    Args:
        n_rows: total number of complaint records to generate.
        seed: random seed for reproducibility.

    Returns:
        A DataFrame with the same columns as the real CFPB export.
    """
    rng = random.Random(seed)
    products = CONFIG.data.target_products
    # Include a handful of out-of-scope products too, so the filtering step
    # in preprocessing has something real to demonstrate.
    all_products = products + ["Mortgage", "Vehicle loan or lease", "Debt collection"]

    rows = []
    for i in range(n_rows):
        product = rng.choice(all_products)
        in_scope = product in products
        has_narrative = rng.random() > 0.15  # ~15% missing narratives, like real data
        narrative = _synthesize_narrative(product, rng) if (has_narrative and in_scope) else (
            _synthesize_narrative(product, rng) if has_narrative else ""
        )
        issue_options = _ISSUE_BANK.get(product, ["General issue"])
        date = pd.Timestamp("2023-01-01") + pd.Timedelta(days=rng.randint(0, 700))

        rows.append(
            {
                "Complaint ID": 1000000 + i,
                "Date received": date.strftime("%Y-%m-%d"),
                "Product": product,
                "Sub-product": "",
                "Issue": rng.choice(issue_options),
                "Sub-issue": "",
                "Consumer complaint narrative": narrative,
                "Company": rng.choice(_COMPANIES),
                "State": rng.choice(_STATES),
                "Submitted via": rng.choice(["Web", "Phone", "Referral", "Postal mail"]),
                "Company response to consumer": rng.choice(
                    ["Closed with explanation", "Closed with monetary relief",
                     "Closed with non-monetary relief", "In progress"]
                ),
                "Timely response?": rng.choice(["Yes", "Yes", "Yes", "No"]),
                "Consumer disputed?": rng.choice(["Yes", "No", "No", "No"]),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic CFPB-style complaint dataset.")
    parser.add_argument("--n-rows", type=int, default=2000, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output", type=Path, default=RAW_COMPLAINTS_FILE, help="Output CSV path."
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_sample_dataset(n_rows=args.n_rows, seed=args.seed)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} synthetic complaint records to {args.output}")


if __name__ == "__main__":
    main()
