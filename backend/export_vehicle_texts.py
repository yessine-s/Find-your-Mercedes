"""Export one factual text per vehicle version. Run with python -m backend.export_vehicle_texts."""
import json
from pathlib import Path

from .vehicle_text import record_to_text, text_chunks


def main():
    root = Path(__file__).resolve().parent
    records = json.loads((root / "sectionn.json").read_text(encoding="utf-8"))
    output = root / "vehicle_texts.jsonl"
    with output.open("w", encoding="utf-8") as stream:
        for record in records:
            text = record_to_text(record)
            chunks = text_chunks({"text": text})
            entry = {"model_name": record.get("model_name"), "version_name": record.get("version_name"),
                     "fiche_url": record.get("fiche_url"), "text": text, "chunks": chunks}
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Exported {len(records)} versions to {output}")


if __name__ == "__main__":
    main()
