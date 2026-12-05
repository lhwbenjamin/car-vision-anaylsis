"""
utils/rag_advisor.py - Multilingual semantic search and LLM reasoning engine (RAG).

Pipeline:
  1. Retrieval: encodes natural-language queries (English/Chinese) with
     `paraphrase-multilingual-MiniLM-L12-v2` (384-dim) and queries the
     normalized FAISS inner-product index (`data/car.index`) for top-K matches.
  2. Augmentation & Generation: formats retrieved car spec rows (`doc_text`)
     into a grounded prompt and calls HKUST Azure-OpenAI (`gpt-4o-mini`) to
     strictly filter numerical constraints (HP, year, fuel economy, gearbox)
     and recommend best-fitting vehicles without hallucination.
"""

import os
import faiss
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from openai import OpenAI

class CarRAGAdvisor:
    def __init__(
        self,
        index_path: str = "data/car.index",
        csv_path: str = "data/car_specs_enriched.csv",
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        api_key: str | None = None,
        base_url: str = "https://hkust.azure-api.net/hkust-genai/v1"
    ):

        self.embed_model = SentenceTransformer(model_name)
        self.index = faiss.read_index(index_path)
        self.df = pd.read_csv(csv_path, low_memory=False)
        
        key = api_key or os.environ.get("HKUST_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if key:
            self.llm_client = OpenAI(
                base_url=base_url,
                api_key=key,
                default_headers={"api-key": key},
            )
        else:
            self.llm_client = None

    def retrieve(self, query: str, top_k: int = 8) -> pd.DataFrame:
        """【R: Retrieval Retrieve the top_k most semantically relevant cars from the dataset."""
        q_vec = self.embed_model.encode([query], normalize_embeddings=True)
        q_vec = np.ascontiguousarray(q_vec, dtype="float32")
        
        scores, indices = self.index.search(q_vec, top_k)
        
        results = self.df.iloc[indices[0]].copy()
        results["similarity_score"] = scores[0]
        return results

    def ask(self, user_query: str, top_k: int = 8, gpt_model: str = "gpt-4o-mini") -> tuple[str, pd.DataFrame]:
        """【R + A + G】Retrieve data -> Build Prompt -> Call HKUST GPT for analysis and recommendations."""
        # 1.【R: Retrieval】Search top_k relevant records
        retrieved_df = self.retrieve(user_query, top_k=top_k)
        
        if not self.llm_client:
            return "⚠️ HKUST API Key is not set. Showing only the retrieved relevant car models below.", retrieved_df

        # 2.【A: Augmented】Format the retrieved dataset context
        context_blocks = []
        for i, (_, row) in enumerate(retrieved_df.iterrows(), start=1):
            context_blocks.append(f"[Candidate Vehicle {i}] (Similarity: {row['similarity_score']:.2f})\n{row['doc_text']}")
        context_str = "\n\n".join(context_blocks)

        system_prompt = """You are a professional automotive buying advisor. Answer the user's question strictly based on the provided [Database Retrieval Results].
                [Strict Rules]:
                1. Carefully verify numerical criteria (such as horsepower/HP, year, fuel efficiency, transmission, etc.) and proactively filter out candidate vehicles that do not meet the user's requirements.
                2. Rely solely on the provided data; never fabricate car models or specifications that are not in the database.
                3. If none of the candidate vehicles meet all of the user's strict criteria, state this honestly and list the closest alternative models.
                4. Provide a clear, well-structured recommendation of the top 1 to 3 most suitable cars in English, explaining the reasons for each choice."""

        user_prompt = f"[Database Retrieval Results]:\n{context_str}\n\n[User Question]:\n{user_query}"

        # 3.【G: Generation】Call HKUST GenAI API
        response = self.llm_client.chat.completions.create(
            model=gpt_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )
        return response.choices[0].message.content, retrieved_df
