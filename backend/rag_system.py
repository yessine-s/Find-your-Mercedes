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


DEFAULT_DATA = Path(__file__).resolve().parent / "sectionn.json"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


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


def record_to_text(record: dict) -> str:
    model = str(record.get("model_name") or "").strip()
    version = str(record.get("version_name") or "").strip()
    identity = " ".join(part for part in ("Mercedes-Benz", model, version) if part)
    paragraphs = [f"{identity}."]
    if record.get("price_dt") is not None:
        paragraphs.append(f"Its listed price is {record['price_dt']} Tunisian dinars.")

    available_features = []
    specifications = []
    for field, value in record.items():
        if field in {"brand", "model_name", "version_name", "price_dt", "model_url", "fiche_url", "image_url"}:
            continue
        if isinstance(value, dict) and "available" in value:
            # Keep unavailable options in structured data, but omit them from
            # the semantic-search text as requested.
            if value.get("available") is False:
                continue
            if value.get("available") is None:
                continue
            detail = value.get("details")
            if isinstance(detail, list):
                detail = ", ".join(map(str, detail))
            if detail:
                available_features.append(f"{field}: {detail}")
            else:
                available_features.append(field)
            continue
        if value is not None:
            specifications.append(f"{field}: {value}")

    if available_features:
        paragraphs.append("Available equipment includes " + "; ".join(available_features) + ".")
    if specifications:
        paragraphs.append("Its specifications are " + "; ".join(specifications) + ".")
    if record.get("fiche_url"):
        paragraphs.append(f"Source fiche: {record['fiche_url']}")
    return "\n\n".join(paragraphs)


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
        self.embeddings = self.model.encode(
            [doc["text"] for doc in self.documents],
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
        scores = self.embeddings @ query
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
               groq_model: str | None = None) -> str:
        """Retrieve relevant car records and ask Groq to answer from those facts."""
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Set it in PowerShell before launching this script."
            )

        try:
            from groq import Groq
        except ImportError as error:
            raise RuntimeError(
                "Groq's Python client is missing. Install it with: python -m pip install groq"
            ) from error

        matches = self.search(question, top_k=top_k)
        context = []
        for match in matches:
            record = match["record"]
            context.append(
                f"Similarity: {match['score']:.3f}\n"
                f"{match['text']}\n"
                f"Fiche URL: {record.get('fiche_url')}"
            )

        client = Groq(api_key=api_key)
        selected_model = groq_model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        completion = client.chat.completions.create(
            model=selected_model,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You answer questions about Mercedes-Benz versions listed in Tunisia. "
                        "Use only the supplied records. Do not invent values or combine facts "
                        "from different versions. If the records do not establish an answer, "
                        "say that the data does not specify it. Cite the relevant fiche URL(s). "
                        "Write in the same language as the user's question. Use plain text only. "
                        "Do not use Markdown or formatting symbols such as #, *, backticks, pipes, "
                        "or Markdown tables. Format answers for easy scanning: start with a one-sentence "
                        "direct answer, then use a separate short block for each version. Put the "
                        "version name on its own line, followed by labeled lines such as Price, "
                        "Main features, Key specifications, and Source. Use line breaks rather "
                        "than bullets or tables. Avoid repeating the same facts in a separate "
                        "summary after listing versions. Include only relevant supplied facts; "
                        "do not infer shared equipment or claim versions are identical unless the "
                        "records explicitly support that. Use short bullet lists for equipment. "
                        "For questions asking for all versions or a maximum/minimum, the retrieved "
                        "records may be incomplete; clearly say when you cannot verify an exhaustive "
                        "answer from the supplied records."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nRetrieved car records:\n\n" + "\n\n---\n\n".join(context),
                },
            ],
        )
        return completion.choices[0].message.content or "No answer was returned."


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
