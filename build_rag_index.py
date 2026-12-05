"""
build_rag_index.py - offline vector index builder

Reads `data/car_specs.csv`, combines the cleaned spec table
(utils/specs_matcher.load_specs) with the NLP-extracted columns
(utils/nlp_extractor), builds one natural-language document per car, then
encodes all ~30k documents with a multilingual sentence-transformers model
and stores a FAISS index for local semantic search.

Outputs
-------
    data/car_specs_enriched.csv   specs + NLP columns + doc_text
    models/car_faiss.index        FAISS inner-product (cosine) index
    models/car_vectors.npy        embedding matrix (for filtered-subset search)

Usage (from the project root):
    python build_rag_index.py

Notes
-----
- First run downloads the embedding model (~120 MB) from Hugging Face;
  after that it is cached locally in ~/.cache/huggingface.
- Row order in the enriched CSV matches the FAISS/vector row ids 1:1,
  which is how utils/rag_advisor.py maps a search hit back to a car.
"""

import argparse
import os

import numpy as np
import pandas as pd

from utils.specs_matcher import load_specs
from utils.nlp_extractor import normalize_headers, extract_nlp_columns, row_to_text

ENRICHED_CSV = "data/car_specs_enriched.csv"
FAISS_INDEX = "models/car_faiss.index"
VECTORS_NPY = "models/car_vectors.npy"

# Multilingual model: supports querying the English car corpus directly in
# Traditional Chinese (paraphrase task, 384-dim, ~450 MB).
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

BATCH_SIZE = 64


# ---------------------------------------------------------------------------
def build_enriched(csv_path: str) -> pd.DataFrame:
    """specs_matcher table + NLP columns + doc_text, row-order preserved."""
    specs = load_specs(csv_path)

    raw = pd.read_csv(csv_path, index_col=0, low_memory=False)
    raw.columns = normalize_headers(raw.columns)

    nlp = extract_nlp_columns(raw)
    nlp = nlp.iloc[specs["org_idx"]].reset_index(drop=True)

    make_col = next(
        (c for c in ("company", "make", "brand", "manufacturer")
         if c in raw.columns), None
    )
    if make_col is not None:
        keep = raw[make_col].astype(str).str.strip().str.len() > 0
        nlp = nlp.loc[keep]
    nlp = nlp.reset_index(drop=True)


    if len(nlp) != len(specs):
        print(f"[warn] row mismatch: specs={len(specs)} nlp={len(nlp)}; "
              "falling back to truncating to the shorter table.")
        n = min(len(nlp), len(specs))
        specs, nlp = specs.iloc[:n], nlp.iloc[:n]


    enriched = pd.concat([specs.drop(columns=["org_idx"]), nlp], axis=1)

    enriched["doc_text"] = [row_to_text(r) for r in enriched.to_dict(orient="records")]
    return enriched


def encode_documents(texts: list, batch_size: int) -> np.ndarray:
    """Embed all documents with a progress bar; L2-normalized (cosine)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers is not installed.\n"
            "Run:  pip install -r requirements.txt\n"
            f"(original error: {exc})"
        ) from exc

    print(f"Loading embedding model: {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL)
    print(f"Encoding {len(texts):,} documents "
          f"(batch_size={batch_size}, first run may download the model) ...")
    
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vectors.astype("float32")


from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import faiss
def build_faiss_index(vectors: np.ndarray) -> "faiss.Index":
    """Inner-product index over normalized vectors == cosine similarity."""
    try:
        import faiss
    except ImportError as exc:
        raise SystemExit(
            "faiss-cpu is not installed.\n"
            "Run:  pip install -r requirements.txt\n"
            f"(original error: {exc})"
        ) from exc

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(vectors, dtype="float32"))
    return index


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Build the local RAG index")
    parser.add_argument("--csv", default="data/car_specs.csv",
                        help="raw Kaggle CSV path")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise SystemExit(f"{args.csv} not found - see README section 1.")

    # 1) enriched table ------------------------------------------------------
    print(f"[1/3] Building enriched table from {args.csv} ...")
    enriched = build_enriched(args.csv)
    os.makedirs(os.path.dirname(ENRICHED_CSV), exist_ok=True)
    enriched.to_csv(ENRICHED_CSV, index=False)
    print(f"    saved {len(enriched):,} rows -> {ENRICHED_CSV}")
    print(f"    example doc: {enriched['doc_text'].iloc[0][:160]} ...")

    # 2) embeddings -----------------------------------------------------------
    print("[2/3] Encoding documents with the multilingual model ...")
    vectors = encode_documents(enriched["doc_text"].tolist(), args.batch_size)

    # 3) FAISS index + raw vectors --------------------------------------------
    print("[3/3] Building FAISS index ...")
    index = build_faiss_index(vectors)
    os.makedirs(os.path.dirname(FAISS_INDEX), exist_ok=True)

    import faiss  # guaranteed importable after build_faiss_index succeeded
    faiss.write_index(index, FAISS_INDEX)
    np.save(VECTORS_NPY, vectors)
    print(f"    saved {index.ntotal:,} vectors (dim={index.d}) -> {FAISS_INDEX}")
    print(f"    saved raw embedding matrix -> {VECTORS_NPY}")
    print("\nDone. Start the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()
