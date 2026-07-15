#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Pipeline overview:
# 1. Fetch Cognitive Atlas concept names, aliases, and definitions from the API.
# 2. Convert each concept into a text document and embed all concepts with TF-IDF + SVD.
# 3. Use explicitly provided internal (e.g., autobiographical memory) and external anchor (e.g., visual attention) terms to define the two semantic poles.
# 4. Score every concept by whether it is closer to the external pole or the internal pole.
# 5. Keep only the low-scoring and high-scoring tails of that axis as the internal/external term sets.
# 6. Write the scored concepts, selected tail sets, histogram, and metadata to disk for downstream map analyses.

COGATLAS_CONCEPT_API = "https://www.cognitiveatlas.org/api/v-alpha/concept"
DEFAULT_OUT_DIR = Path("/Users/kennethshinozuka/Macintosh HD - Data/Users/kshinozuka/Documents/Stanford/HMM/Results/cogatlas_internal_external_terms")
RANDOM_STATE = 42
# Number of SVD dimensions used to compress the TF-IDF term-document matrix into a dense semantic space.
N_COMPONENTS = 100
# Fraction of scored terms retained at each tail of the semantic axis (e.g., 0.15 keeps bottom 15% as internal and top 15% as external).
SELECTION_QUANTILE = 0.15



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--internal-anchor",
        action="append",
        dest="internal_anchors",
        default=[],
    )
    p.add_argument(
        "--external-anchor",
        action="append",
        dest="external_anchors",
        default=[],
    )
    return p.parse_args()


# Normalize free text so concept names, aliases, and definitions compare cleanly.
def clean_text(x: str) -> str:
    x = str(x or "").strip().lower()
    x = re.sub(r"\s+", " ", x)
    return x


# Each Cognitive Atlas concept record in the API includes several descriptive fields used here:
# - id: the API identifier for the concept record.
# - name: the primary concept label used for matching and downstream reporting (e.g., autobiographical memory).
# - alias: alternate names or synonymous labels associated with the concept.
# - definition_text: the free-text definition describing what the concept means.
# - id_concept_class: the Cognitive Atlas concept-class identifier describing the type/category of concept.
# Download the Cognitive Atlas concept table and keep the text fields we embed.
def fetch_concepts() -> pd.DataFrame:
    r = requests.get(COGATLAS_CONCEPT_API, timeout=90)
    r.raise_for_status()
    rows = r.json()
    df = pd.DataFrame(rows)
    keep_cols = ["id", "name", "alias", "definition_text", "id_concept_class"]
    for c in keep_cols:
        if c not in df.columns:
            df[c] = ""
    df = df[keep_cols].copy()
    df["name"] = df["name"].map(clean_text)
    df["alias"] = df["alias"].map(clean_text)
    df["definition_text"] = df["definition_text"].map(clean_text)
    df = df[df["name"].str.len() > 0].copy()
    df = df.drop_duplicates(subset=["name"]).reset_index(drop=True)
    return df

# Turn each row from fetch_concepts into a 'text document', i.e., a series of strings
def build_documents(df: pd.DataFrame) -> list[str]:
    docs = []
    for _, r in df.iterrows():
        parts = [r["name"]]
        if r["alias"]:
            parts.append(r["alias"])
        if r["definition_text"]:
            parts.append(r["definition_text"])
        docs.append(" . ".join(parts))
    return docs


# Locate anchor terms in the concept list using exact then substring matching.
def find_anchor_indices(names: pd.Series, anchors: list[str]) -> tuple[list[int], list[str], list[str]]:
    nlist = names.tolist()
    idx = []
    used = []
    missing = []
    for a in anchors:
        a_clean = clean_text(a)
        # Prefer exact matches so anchor definitions are stable when available.
        if a_clean in nlist:
            i = nlist.index(a_clean)
            idx.append(i)
            used.append(nlist[i])
        else:
            # Fall back to the first substring match if the exact concept name differs slightly.
            matches = [i for i, n in enumerate(nlist) if a_clean in n]
            if matches:
                idx.append(matches[0])
                used.append(nlist[matches[0]])
            else:
                missing.append(a_clean)
    return idx, used, missing


# Build the semantic axis, score all concepts, and label the internal/external tails.
# This helper centralizes the TF-IDF + SVD pipeline so downstream scripts can reuse the
# exact same term-scoring logic while varying only the anchor lists and output paths.
def score_terms_from_anchors(
    df: pd.DataFrame,
    internal_anchors: list[str],
    external_anchors: list[str],
    *,
    random_state: int = 42,
    n_components: int = 100,
    selection_quantile: float = 0.15,
) -> tuple[pd.DataFrame, dict]:
    docs = build_documents(df)

    # TF-IDF gives a sparse lexical representation of each concept document.
    # Bigrams help preserve short cognitive phrases like "working memory".
    vect = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.85,
        strip_accents="unicode",
    )
    X = vect.fit_transform(docs)

    # SVD compresses the sparse TF-IDF matrix into a lower-dimensional semantic space.
    # We also guard against requesting more components than the matrix can support.
    n_comp = min(n_components, max(2, X.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=random_state)
    Z = svd.fit_transform(X)

    # Row-normalize embeddings so cosine similarity becomes a clean directional measure.
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

    i_idx, i_used, i_missing = find_anchor_indices(df["name"], internal_anchors)
    e_idx, e_used, e_missing = find_anchor_indices(df["name"], external_anchors)
    if len(i_idx) < 2 or len(e_idx) < 2:
        raise RuntimeError(
            f"Too few anchors matched. internal={len(i_idx)}, external={len(e_idx)}. "
            "Adjust anchor list."
        )

    # Average the matched anchor embeddings to define the two semantic poles.
    c_int = Z[i_idx].mean(axis=0, keepdims=True)
    c_ext = Z[e_idx].mean(axis=0, keepdims=True)
    c_int /= np.linalg.norm(c_int)
    c_ext /= np.linalg.norm(c_ext)

    # Score each concept by whether it is closer to the external centroid than the internal one.
    s_int = cosine_similarity(Z, c_int).ravel()
    s_ext = cosine_similarity(Z, c_ext).ravel()
    # Positive values indicate external-leaning concepts; negative values indicate internal-leaning concepts.
    score = s_ext - s_int

    out = df.copy()
    out["sim_internal"] = s_int
    out["sim_external"] = s_ext
    out["internal_external_score"] = score
    out = out.sort_values("internal_external_score").reset_index(drop=True)

    # Select tail sets rather than using every concept. This produces a cleaner internal set,
    # cleaner external set, and a middle region that is not used downstream.
    q = float(selection_quantile)
    lo = np.quantile(out["internal_external_score"], q)
    hi = np.quantile(out["internal_external_score"], 1 - q)
    out["set_label"] = "middle"
    out.loc[out["internal_external_score"] <= lo, "set_label"] = "internal"
    out.loc[out["internal_external_score"] >= hi, "set_label"] = "external"

    return out


# Write scored terms and selected tails to disk.
def save_term_scoring_outputs(out: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "cogatlas_terms_scored_internal_external.csv"
    out.to_csv(out_csv, index=False)

    out[out["set_label"] == "internal"].to_csv(
        out_dir / "cogatlas_internal_terms_selected.csv", index=False
    )
    out[out["set_label"] == "external"].to_csv(
        out_dir / "cogatlas_external_terms_selected.csv", index=False
    )

    return out_csv


def main() -> None:
    args = parse_args()
    internal_anchors = list(args.internal_anchors)
    external_anchors = list(args.external_anchors)
    if not internal_anchors or not external_anchors:
        raise ValueError(
            "Explicit internal and external anchors are required. Pass repeated "
            "--internal-anchor and --external-anchor flags."
        )

    df = fetch_concepts()
    out = score_terms_from_anchors(
        df,
        internal_anchors,
        external_anchors,
        random_state=RANDOM_STATE,
        n_components=N_COMPONENTS,
        selection_quantile=SELECTION_QUANTILE,
    )
    out_csv = save_term_scoring_outputs(out, DEFAULT_OUT_DIR)

    print("Saved:")
    print(f"- {out_csv}")


if __name__ == "__main__":
    main()
