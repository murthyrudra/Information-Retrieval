import os
import re
import json


def load_bns_sections(base_folder="ilab_sdg/"):
    """
    Load the BNS sections. Each .md file under base_folder/Chapter_*/ is one section.
    Returns a list of {"_id": "Chapter_X/Section_N.md", "section": N, "text": ...}, sorted by section number.
    """
    md_files = []
    for folder in sorted(os.listdir(base_folder)):
        folder_path = os.path.join(base_folder, folder)
        if not os.path.isdir(folder_path):
            continue
        for filename in sorted(os.listdir(folder_path)):
            if not filename.endswith(".md"):
                continue
            with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as file:
                text = file.read()
            match = re.search(r"Section_(\d+)", filename)
            md_files.append({
                "_id": f"{folder}/{filename}",
                "section": int(match.group(1)) if match else None,
                "text": text,
            })
    return sorted(md_files, key=lambda d: (d["section"] is None, d["section"]))


def section_title(text):
    """Return the 'Section N: Title' line of a section, if present."""
    match = re.search(r"Section \d+: .*", text)
    return match.group(0) if match else ""


def load_test_queries(path="data/bns_test_queries.json"):
    """Load the labelled test questions used in the hands-on."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)
