"""Deterministic vehicle descriptions and retrieval chunks."""
import math
from typing import Any


def record_to_text(record: dict) -> str:
    """Build a factual, deterministic description for one catalogue version."""
    def known(value: Any) -> bool:
        if value is None or isinstance(value, float) and not math.isfinite(value):
            return False
        return not isinstance(value, str) or value.strip().casefold() not in {
            "", "nan", "none", "n.c", "n.c.", "n/a"
        }

    identity = " ".join(str(record[key]).strip() for key in ("model_name", "version_name")
                        if known(record.get(key)))
    sections = [f"Mercedes-Benz {identity}. Vehicle version listed in Tunisia."]
    if known(record.get("price_dt")):
        sections.append(f"Listed price / Prix: {record['price_dt']} DT (TND).")

    specs, equipment, unavailable = [], [], []
    ignored = {"brand", "model_name", "version_name", "price_dt", "model_url", "fiche_url", "image_url"}
    for field, value in record.items():
        if field in ignored or field.endswith(("_value", "_unit")) or not known(value):
            continue
        if isinstance(value, dict) and "available" in value:
            if value["available"] is True:
                details = value.get("details")
                if isinstance(details, list):
                    details = ", ".join(str(item) for item in details if known(item))
                equipment.append(f"{field}: {details}" if known(details) else field)
            elif value["available"] is False:
                unavailable.append(field)
        elif not isinstance(value, (dict, list)):
            specs.append(f"{field}: {str(value).replace(' | ', ' ')}")
    for title, entries in (("Technical specifications / Caractéristiques", specs),
                           ("Listed equipment / Équipements disponibles", equipment),
                           ("Marked unavailable in source / Équipements indiqués indisponibles", unavailable)):
        if entries:
            sections.append(title + ": " + "; ".join(entries) + ".")
    if known(record.get("fiche_url")):
        sections.append(f"Source fiche: {record['fiche_url']}")
    return "\n\n".join(sections)


def text_chunks(document: dict) -> list[str]:
    """Keep each embedding focused and repeat the vehicle identity in every chunk."""
    sections = document["text"].split("\n\n")
    identity = sections[0]
    has_price = len(sections) > 1 and sections[1].startswith("Listed price / Prix:")
    chunks = [identity + " " + sections[1]] if has_price else [identity]
    for section in sections[2 if has_price else 1:]:
        if ": " not in section or section.startswith("Source fiche:"):
            continue
        title, entries = section.split(": ", 1)
        batch = []
        for entry in entries.rstrip(".").split("; "):
            candidate = f"{identity} {title}: " + "; ".join(batch + [entry])
            if batch and len(candidate) > 650:
                chunks.append(f"{identity} {title}: " + "; ".join(batch))
                batch = []
            batch.append(entry)
        if batch:
            chunks.append(f"{identity} {title}: " + "; ".join(batch))
    return chunks

