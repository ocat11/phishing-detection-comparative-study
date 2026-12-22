
import re
import csv
import hashlib
from pathlib import Path
from collections import Counter
from urllib.parse import urlparse

from bs4 import BeautifulSoup
import tldextract


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "html" / "mendeley"
SQL_FILE = ROOT / "dataset" / "html" / "index.sql"
OUTPUT = ROOT / "html_based" / "results" / "html_features.csv"

extract_domain = tldextract.TLDExtract(suffix_list_urls=())

FEATURES = [
    "html_size", "title_length", "text_length", "word_count",
    "unique_word_count", "vocabulary_ratio", "avg_word_length",
    "tag_count", "max_dom_depth", "html_text_ratio",
    "div_count", "span_count", "table_count", "image_count",
    "images_without_alt", "form_count", "input_count",
    "password_input_count", "email_input_count",
    "hidden_input_count", "submit_input_count",
    "text_input_count", "empty_form_action_count",
    "external_form_action_count", "link_count",
    "same_host_link_count", "different_host_link_count",
    "other_link_count", "empty_link_count",
    "javascript_link_count", "ip_link_count", "script_count",
    "internal_script_count", "external_script_count",
    "iframe_count", "button_count", "meta_count",
    "http_url_count", "https_url_count", "relative_url_count",
    "password_keyword", "login_keyword"
]



def parse_sql():
    text = SQL_FILE.read_text(encoding="utf-8", errors="replace")

    pattern = re.compile(
        r"\(\s*(\d+)\s*,\s*'((?:\\.|''|[^'])*)'\s*,"
        r"\s*'((?:\\.|''|[^'])*)'\s*,\s*([01])\s*,"
        r"\s*'((?:\\.|''|[^'])*)'\s*\)",
        re.DOTALL
    )

    records = {}

    for m in pattern.finditer(text):
        url = m.group(2).replace("\\'", "'").replace("\\\\", "\\")
        website = m.group(3).replace("\\'", "'").replace("\\\\", "\\")
        result = int(m.group(4))

        filename = Path(website).name

        records[Path(filename).stem] = {
            "url": url,
            "label": 1 if result == 1 else 0
        }

    return records


def host_of(value):
    try:
        return (urlparse(value).hostname or "").lower()
    except Exception:
        return ""


def registered_domain(url):
    host = host_of(url)
    if not host:
        return ""
    result = extract_domain(host)
    return result.top_domain_under_public_suffix or host


def extract_features(path, page_url):
    raw = path.read_bytes()
    html = raw.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    text = soup.get_text(" ", strip=True)
    words = re.findall(r"\b\w+\b", text.lower())

    tags = soup.find_all(True)
    tag_counts = Counter(tag.name for tag in tags)

    title = soup.title.get_text(strip=True) if soup.title else ""

    page_host = host_of(page_url)

    def classify_link(value):
        value = (value or "").strip()
        if not value or value == "#":
            return "empty"

        if value.lower().startswith("javascript:"):
            return "javascript"

        parsed = urlparse(value)

        if parsed.scheme in ("http", "https"):
            target = (parsed.hostname or "").lower()
            if target and target == page_host:
                return "same"
            if target:
                return "different"

        return "other"

    links = soup.find_all("a", href=True)
    link_types = [classify_link(a.get("href")) for a in links]

    forms = soup.find_all("form")
    external_forms = 0
    empty_forms = 0

    for form in forms:
        action = (form.get("action") or "").strip()
        if not action:
            empty_forms += 1
        elif host_of(action) and host_of(action) != page_host:
            external_forms += 1

    inputs = soup.find_all("input")

    password_inputs = sum(
        (x.get("type") or "").lower() == "password" for x in inputs
    )
    email_inputs = sum(
        (x.get("type") or "").lower() == "email" for x in inputs
    )
    hidden_inputs = sum(
        (x.get("type") or "").lower() == "hidden" for x in inputs
    )
    submit_inputs = sum(
        (x.get("type") or "").lower() == "submit" for x in inputs
    )
    text_inputs = sum(
        (x.get("type") or "text").lower() == "text" for x in inputs
    )

    scripts = soup.find_all("script")
    internal_scripts = sum(not s.get("src") for s in scripts)
    external_scripts = sum(bool(s.get("src")) for s in scripts)

    images = soup.find_all("img")
    images_without_alt = sum(not img.get("alt") for img in images)

    url_values = []
    for tag in tags:
        for attr in ("href", "src", "action"):
            value = tag.get(attr)
            if isinstance(value, str) and value.strip():
                url_values.append(value.strip())

    http_count = sum(v.lower().startswith("http://") for v in url_values)
    https_count = sum(v.lower().startswith("https://") for v in url_values)
    relative_count = sum(
        not urlparse(v).scheme and not v.startswith("//")
        for v in url_values
    )

    ip_pattern = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    ip_links = sum(bool(ip_pattern.search(a.get("href", ""))) for a in links)

    depth = 0
    max_depth = 0
    stack = [(soup, 0)]

    while stack:
        node, level = stack.pop()
        max_depth = max(max_depth, level)
        for child in node.find_all(recursive=False):
            stack.append((child, level + 1))

    lower_html = html.lower()
    lower_text = text.lower()

    features = {
        "html_size": len(raw),
        "title_length": len(title),
        "text_length": len(text),
        "word_count": len(words),
        "unique_word_count": len(set(words)),
        "vocabulary_ratio": len(set(words)) / max(len(words), 1),
        "avg_word_length": (
            sum(len(w) for w in words) / max(len(words), 1)
        ),
        "tag_count": len(tags),
        "max_dom_depth": max_depth,
        "html_text_ratio": len(text) / max(len(raw), 1),
        "div_count": tag_counts["div"],
        "span_count": tag_counts["span"],
        "table_count": tag_counts["table"],
        "image_count": len(images),
        "images_without_alt": images_without_alt,
        "form_count": len(forms),
        "input_count": len(inputs),
        "password_input_count": password_inputs,
        "email_input_count": email_inputs,
        "hidden_input_count": hidden_inputs,
        "submit_input_count": submit_inputs,
        "text_input_count": text_inputs,
        "empty_form_action_count": empty_forms,
        "external_form_action_count": external_forms,
        "link_count": len(links),
        "same_host_link_count": link_types.count("same"),
        "different_host_link_count": link_types.count("different"),
        "other_link_count": link_types.count("other"),
        "empty_link_count": link_types.count("empty"),
        "javascript_link_count": link_types.count("javascript"),
        "ip_link_count": ip_links,
        "script_count": len(scripts),
        "internal_script_count": internal_scripts,
        "external_script_count": external_scripts,
        "iframe_count": len(soup.find_all("iframe")),
        "button_count": len(soup.find_all("button")),
        "meta_count": len(soup.find_all("meta")),
        "http_url_count": http_count,
        "https_url_count": https_count,
        "relative_url_count": relative_count,
        "password_keyword": int("password" in lower_html),
        "login_keyword": int(
            "login" in lower_html or "sign in" in lower_text
        )
    }

    return features


def main():
    print("=" * 55)
    print("MENDELEY HTML FEATURE EXTRACTION")
    print("=" * 55)

    if not DATA.exists() or not SQL_FILE.exists():
        raise FileNotFoundError("Mendeley folder or index.sql not found.")

    records = parse_sql()
    print("SQL records parsed:", len(records))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    failed = 0
    unmatched = 0
    counts = Counter()

    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["rec_id", *FEATURES, "label", "registered_domain"]
        )
        writer.writeheader()

        for category, expected_label in [
            ("phishing", 1),
            ("legitimate", 0)
        ]:
            folder = DATA / category

            for path in folder.glob("*.html"):
                rec_id = path.stem
                record = records.get(rec_id)

                if record is None or record["label"] != expected_label:
                    unmatched += 1
                    continue

                try:
                    features = extract_features(path, record["url"])
                    domain = registered_domain(record["url"])

                    if not domain:
                        unmatched += 1
                        continue

                    row = {
                        "rec_id": rec_id,
                        **features,
                        "label": expected_label,
                        "registered_domain": domain
                    }

                    writer.writerow(row)
                    total += 1
                    counts[category] += 1

                    if total % 2000 == 0:
                        print("Processed:", total)

                except Exception as e:
                    failed += 1
                    print("Failed:", path.name, str(e))

    print("\n========== EXTRACTION REPORT ==========")
    print("Successful rows:", total)
    print("Phishing:", counts["phishing"])
    print("Legitimate:", counts["legitimate"])
    print("Unmatched records:", unmatched)
    print("Failed files:", failed)
    print("Feature count:", len(FEATURES))
    print("Output:", OUTPUT)
    print("=======================================")


if __name__ == "__main__":
    main()
