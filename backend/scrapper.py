#!/usr/bin/env python3
"""Scrape new Mercedes-Benz models, versions and fiche technique data from Automobile.tn.

Usage:
    python scrapper.py
    python scrapper.py --delay 1.5 --out automobile_tn_mercedes

Creates a JSON file with nested specification groups and a CSV with one row per
version and one column per specification (group names are included in headers).
"""

import argparse
import csv
import json
import re
import time
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.automobile.tn"
BRAND_URL = f"{BASE_URL}/fr/neuf/mercedes-benz"
BRAND_PREFIX = "/fr/neuf/mercedes-benz/"
GENERIC_LINK_TEXT = {"fiche technique", "devis gratuit", "comparer", "tout comparer"}
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def fetch(url: str, session: requests.Session, retries: int = 3) -> BeautifulSoup:
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, headers=HEADERS, timeout=30)
            response.raise_for_status()
            # Pass bytes to BeautifulSoup so it can honor the page's declared charset.
            return BeautifulSoup(response.content, "lxml")
        except requests.RequestException as error:
            last_error = error
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last_error}")


def canonical_path(url: str) -> str:
    return urldefrag(urljoin(BASE_URL, url))[0].rstrip("/")


def model_root_from_url(url: str) -> str | None:
    path = urlparse(urljoin(BASE_URL, url)).path
    if not path.startswith(BRAND_PREFIX):
        return None
    model_slug = path[len(BRAND_PREFIX):].split("/", 1)[0]
    if not model_slug or model_slug in {"devis", "financement"}:
        return None
    return f"{BASE_URL}{BRAND_PREFIX}{model_slug}"


def fiche_url_from_url(url: str) -> str | None:
    path = urlparse(urljoin(BASE_URL, url)).path
    if not path.startswith(BRAND_PREFIX):
        return None
    remainder = path[len(BRAND_PREFIX):].split("/")
    if len(remainder) < 2 or not remainder[0] or not remainder[1]:
        return None
    if remainder[1] in {"devis", "financement"}:
        return None
    return f"{BASE_URL}{BRAND_PREFIX}{remainder[0]}/{remainder[1]}"


def scrape_model_roots(session: requests.Session) -> tuple[list[str], dict[str, set[str]]]:
    soup = fetch(BRAND_URL, session)
    roots = set()
    direct_fiches: dict[str, set[str]] = {}
    for anchor in soup.find_all("a", href=True):
        root = model_root_from_url(anchor["href"])
        if root:
            roots.add(root)
            fiche = fiche_url_from_url(anchor["href"])
            if fiche:
                direct_fiches.setdefault(root, set()).add(fiche)
    return sorted(roots), direct_fiches


def friendly_model_from_root(root_url: str) -> str:
    slug = urlparse(root_url).path.rsplit("/", 1)[-1]
    tokens = slug.split("-")
    acronyms = {"gla", "glb", "glc", "gle", "gls", "eqe", "eqs", "cle", "cla", "amg", "suv"}
    words = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        lower = token.lower()
        if lower in acronyms:
            words.append(lower.upper())
        elif lower == "classe":
            words.append("Classe")
        elif lower == "plug" and i + 1 < len(tokens) and tokens[i + 1].lower() == "in":
            words.append("Plug-in")
            i += 1
        elif lower == "coupe":
            words.append("Coupé")
        elif lower == "electric":
            words.append("Électrique")
        elif len(token) == 1:
            words.append(token.upper())
        else:
            words.append(token.capitalize())
        i += 1
    return " ".join(words)


def get_model_name(soup: BeautifulSoup, root_url: str) -> str:
    root_path = urlparse(root_url).path
    # On model landing pages the first h3 is the model heading.
    for heading in soup.find_all(["h1", "h2", "h3"]):
        text = clean(heading.get_text(" ", strip=True))
        if text and "mercedes" in text.lower() and "fiche technique" not in text.lower():
            return re.sub(r"^Mercedes-Benz\s*", "", text, flags=re.I).strip()
    return root_path.rsplit("/", 1)[-1].replace("-", " ").title()


def parse_price(text: str) -> int | None:
    match = re.search(r"([\d][\d .\u00a0,]*)\s*DT\b", text, re.I)
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(1))
    return int(digits) if digits else None


def version_links(model_soup: BeautifulSoup, root_url: str) -> dict[str, dict]:
    """Return version detail URLs and any price info shown on the model page."""
    root_path = urlparse(canonical_path(root_url)).path
    versions = {}
    for row in model_soup.find_all("tr"):
        row_links = []
        for anchor in row.find_all("a", href=True):
            url = canonical_path(anchor["href"])
            path = urlparse(url).path
            if not path.startswith(root_path + "/"):
                continue
            remainder = path[len(root_path) + 1:]
            if not remainder or "/" in remainder:
                continue
            label = clean(anchor.get_text(" ", strip=True))
            if label.lower() in GENERIC_LINK_TEXT:
                continue
            row_links.append((url, label))
        if not row_links:
            continue

        row_text = clean(row.get_text(" ", strip=True))
        prices = re.findall(r"([\d][\d .\u00a0,]*)\s*DT\b", row_text, re.I)
        parsed_prices = []
        for raw in prices:
            number = re.sub(r"\D", "", raw)
            if number:
                parsed_prices.append(int(number))
        for url, label in row_links:
            info = versions.setdefault(url, {"version_name": label or None})
            if label and not info.get("version_name"):
                info["version_name"] = label
            if parsed_prices:
                info["price_dt"] = parsed_prices[-1]
                if len(parsed_prices) > 1:
                    info["previous_price_dt"] = parsed_prices[0]
    return versions


def extract_specs(soup: BeautifulSoup) -> dict[str, dict[str, object]]:
    grouped: dict[str, dict[str, object]] = {}
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        first_cells = rows[0].find_all(["th", "td"], recursive=False)
        if len(first_cells) != 1:
            continue
        section = clean(first_cells[0].get_text(" ", strip=True))
        if not section:
            continue
        fields = grouped.setdefault(section, {})
        for row in rows[1:]:
            cells = row.find_all(["th", "td"], recursive=False)
            if len(cells) < 2:
                continue
            label = clean(cells[0].get_text(" ", strip=True))
            value = clean(cells[1].get_text(" | ", strip=True))
            if label:
                fields[label] = value if value else True
    return grouped


def scrape_version(url: str, session: requests.Session, model_name: str,
                   version_info: dict) -> dict:
    soup = fetch(url, session)
    specs = extract_specs(soup)
    title = clean(soup.title.get_text(" ", strip=True)) if soup.title else None
    detail_heading = next(
        (clean(h.get_text(" ", strip=True)) for h in soup.find_all(["h2", "h3", "h4"])
         if "mercedes" in h.get_text(" ", strip=True).lower()
         and "fiche technique" not in h.get_text(" ", strip=True).lower()),
        None,
    )
    version_name = version_info.get("version_name")
    if not version_name and detail_heading:
        version_name = re.sub(r"^Mercedes-Benz\s*", "", detail_heading, flags=re.I)
        if model_name and version_name.lower().startswith(model_name.lower()):
            version_name = version_name[len(model_name):].strip()

    description = soup.find("meta", attrs={"name": "description"})
    image = soup.find("meta", attrs={"property": "og:image"})
    if not image:
        image = soup.find("meta", attrs={"name": "twitter:image"})

    record = {
        "brand": "Mercedes-Benz",
        "model_name": model_name,
        "version_name": version_name,
        "model_url": None,
        "fiche_url": url + "#specs",
        "page_title": title,
        "description": clean(description.get("content", "")) if description else None,
        "price_dt": version_info.get("price_dt") or parse_price(title or ""),
        "previous_price_dt": version_info.get("previous_price_dt"),
        "image_url": urljoin(BASE_URL, image.get("content", "")) if image and image.get("content") else None,
        "specifications": specs,
    }
    return record


def scrape_all(delay: float) -> list[dict]:
    records = []
    with requests.Session() as session:
        roots, direct_fiches = scrape_model_roots(session)
        print(f"Found {len(roots)} Mercedes-Benz model pages.")
        for model_index, root in enumerate(roots, 1):
            try:
                model_soup = fetch(root, session)
            except RuntimeError as error:
                print(f"  ! Could not read model page {root}: {error}")
                continue
            variants = version_links(model_soup, root)
            model_specs = extract_specs(model_soup)
            is_detail_page = (
                len(model_specs) >= 5
                and "Motorisation" in model_specs
                and "Transmission" in model_specs
            )
            model_name = (friendly_model_from_root(root) if is_detail_page
                          else get_model_name(model_soup, root))
            if not variants and is_detail_page:
                # Some models have a single version and the catalogue links directly to its fiche.
                candidate_fiches = direct_fiches.get(root, set())
                fiche_url = sorted(candidate_fiches)[0] if candidate_fiches else canonical_path(root)
                variants[fiche_url] = {"version_name": None}
            elif not variants:
                # A one-version model can expose the fiche link outside a version table.
                for fiche_url in sorted(direct_fiches.get(root, set())):
                    variants[fiche_url] = {"version_name": None}
            print(f"[{model_index}/{len(roots)}] {model_name}: {len(variants)} version(s)")
            for version_url, info in variants.items():
                try:
                    record = scrape_version(version_url, session, model_name, info)
                    record["model_url"] = root
                    records.append(record)
                except RuntimeError as error:
                    print(f"  ! Could not read version {version_url}: {error}")
                time.sleep(delay)
            time.sleep(delay)
    return records


def save(records: list[dict], prefix: str) -> None:
    with open(f"{prefix}.json", "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    spec_columns = sorted({
        f"{section} | {field}"
        for record in records
        for section, fields in record.get("specifications", {}).items()
        for field in fields
    })
    base_columns = ["brand", "model_name", "version_name", "price_dt", "previous_price_dt",
                    "model_url", "fiche_url", "page_title", "description", "image_url"]
    columns = base_columns + spec_columns
    with open(f"{prefix}.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in base_columns}
            for section, fields in record.get("specifications", {}).items():
                for field, value in fields.items():
                    row[f"{section} | {field}"] = value
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Mercedes-Benz models and fiches from Automobile.tn")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="seconds to wait between page requests (default: 1)")
    parser.add_argument("--out", default="automobile_tn_mercedes",
                        help="output filename prefix (creates .json and .csv)")
    args = parser.parse_args()
    if args.delay < 0:
        parser.error("--delay must be zero or greater")

    records = scrape_all(args.delay)
    save(records, args.out)
    populated = sum(bool(record.get("specifications")) for record in records)
    print(f"Saved {len(records)} versions to {args.out}.json and {args.out}.csv; "
          f"{populated} have fiche specifications.")


if __name__ == "__main__":
    main()
