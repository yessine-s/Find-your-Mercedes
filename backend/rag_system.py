"""Small hybrid retrieval layer for the Mercedes-Benz version JSON.

Semantic search is used to discover relevant versions. Exact lookups and
comparisons use the structured records so exhaustive/numeric questions do not
depend on vector ranking.

Install once in the notebook's Python environment:
    python -m pip install sentence-transformers numpy
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from .vehicle_text import record_to_text, text_chunks


DEFAULT_DATA = Path(__file__).resolve().parent / "sectionn.json"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2" #bge
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def normalize(text: Any) -> str:
    text = unicodedata.normalize("NFKD", str(text or "").casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def value_to_text(value: Any) -> str:
    if isinstance(value, dict) and "available" in value:
        if value["available"] is False:
            return "not available on this version"
        if value["available"] is None:
            return "not specified in the source fiche"
        if "details" in value:
            details = value["details"]
            if isinstance(details, list):
                details = ", ".join(map(str, details))
            return f"available; {details}"
        return "available"
    if value is None:
        return "not specified in the source fiche"
    return str(value)




class MercedesRAG:
    def __init__(self, json_path: str | Path = DEFAULT_DATA,
                 model_name: str = DEFAULT_MODEL):
        self.json_path = Path(json_path)
        self.records = json.loads(self.json_path.read_text(encoding="utf-8"))
        if not isinstance(self.records, list) or not self.records:
            raise ValueError("Input JSON must be a non-empty array of version records.")
        self.documents = [
            {
                "id": str(index),
                "text": record_to_text(record),
                "metadata": {
                    "model_name": record.get("model_name"),
                    "version_name": record.get("version_name"),
                    "price_dt": record.get("price_dt"),
                    "fiche_url": record.get("fiche_url"),
                    "image_url": record.get("image_url"),
                },
                "record": record,
            }
            for index, record in enumerate(self.records)
        ]
        self.model = SentenceTransformer(model_name)
        self.chunks = [(index, chunk) for index, doc in enumerate(self.documents)
                       for chunk in text_chunks(doc)]
        self.embeddings = self.model.encode(
            [chunk for _, chunk in self.chunks],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        self._identity = {
            (normalize(r.get("model_name")), normalize(r.get("version_name"))): r
            for r in self.records
        }

    def search(self, question: str, top_k: int = 5) -> list[dict]:
        """Semantic discovery: return top-k version documents with similarity scores."""
        query = self.model.encode(
            [question], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        chunk_scores = self.embeddings @ query
        scores = np.full(len(self.documents), -np.inf)
        for (index, _), score in zip(self.chunks, chunk_scores):
            scores[index] = max(scores[index], score)
        indices = np.argsort(scores)[::-1][:max(0, min(top_k, len(self.documents)))]
        return [
            {"score": float(scores[i]), **self.documents[i]}
            for i in indices
        ]

    def exact_version(self, model_name: str, version_name: str) -> dict | None:
        """Exact normalized model/version match, ignoring case and accents."""
        return self._identity.get((normalize(model_name), normalize(version_name)))

    def feature_versions(self, feature_name: str, available: bool = True) -> list[dict]:
        """Find every version whose named feature has the requested availability."""
        target = normalize(feature_name)
        matches = []
        for record in self.records:
            field = next((key for key in record if normalize(key) == target), None)
            if field is None:
                continue
            value = record[field]
            if isinstance(value, dict) and value.get("available") is available:
                matches.append(record)
        return matches

    def compare_numeric(self, field_name: str, largest: bool = True) -> dict | None:
        """Return the record with the greatest/smallest numeric value in a field.

        Numeric cells may be plain numbers or strings like '163 | ch'.
        Non-numeric, unavailable, and unknown values are skipped.
        """
        target = normalize(field_name)
        candidates = []
        for record in self.records:
            field = next((key for key in record if normalize(key) == target), None)
            if field is None:
                continue
            value = record[field]
            if isinstance(value, dict):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number = float(value)
            elif isinstance(value, str):
                match = re.search(r"[-+]?\d+(?:[.,]\d+)?", value.replace("\u00a0", " "))
                if not match:
                    continue
                number = float(match.group().replace(",", "."))
            else:
                continue
            candidates.append((number, record, value))
        if not candidates:
            return None
        number, record, original = (max if largest else min)(candidates, key=lambda item: item[0])
        return {"value": original, "numeric_value": number, "record": record}

    def price_for(self, model_name: str, version_name: str) -> dict | None:
        record = self.exact_version(model_name, version_name)
        if record is None:
            return None
        return {
            "model_name": record.get("model_name"),
            "version_name": record.get("version_name"),
            "price_dt": record.get("price_dt"),
            "fiche_url": record.get("fiche_url"),
        }

    def answer(self, question: str, top_k: int = 5,
               gemini_model: str | None = None, matches: list[dict] | None = None) -> str:
        """Generate a grounded answer with Gemini using retrieved vehicle records."""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        from google import genai
        from google.genai import types

        if matches is None:
            matches = self.search(question, top_k=top_k)
        context = "\n\n---\n\n".join(match["text"] for match in matches)
        client = genai.Client(api_key=api_key)
        try:
            response = client.models.generate_content(
                model=gemini_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
                contents=f"Question: {question}\n\nVehicle records:\n{context}",
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "Answer questions about Mercedes-Benz versions listed in Tunisia. "
                        "Use only supplied records. Never invent values or combine facts from different versions. "
                        "If data does not establish an answer, say so. Cite relevant fiche URLs. "
                        "Write in the user's language. Give a direct, concise answer and relevant details. "
                        "Do not claim exhaustive results or a maximum when only a subset was retrieved."
                    ),
                ),
            )
            return response.text or "No answer was returned."
        finally:
            client.close()


if __name__ == "__main__":
    rag = MercedesRAG()
    print(f"Loaded {len(rag.records)} versions and embedded {len(rag.documents)} documents.")
    print("\nDescriptive text for the first version:\n")
    print(rag.documents[0]["text"])
    print("\nAsk a question about the cars. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if question.casefold() in {"exit", "quit", "q"}:
            print("Goodbye.")
            break
        if not question:
            continue
        try:
            print("\nAssistant:", rag.answer(question))
        except Exception as error:
            print(f"\nError: {error}")
