import json


INPUT_FILE = "sample_50k.ndjson"
OUTPUT_FILE = "processed_50k.ndjson"


def extract_infobox_fields(infobox_list):

    extracted = {}

    if not infobox_list:
        return extracted

    def recursive_extract(parts):

        for part in parts:

            # Nested parts
            if "has_parts" in part:
                recursive_extract(part["has_parts"])

            # Actual infobox field
            elif part.get("type") == "field":

                key = part.get("name")
                value = part.get("value")

                if key and value:
                    extracted[key] = value

    for box in infobox_list:
        recursive_extract(box.get("has_parts", []))

    return extracted


with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
     open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

    for line in infile:

        article = json.loads(line)

        # Dynamic infobox extraction
        infobox_data = extract_infobox_fields(
            article.get("infobox", [])
        )

        # Extract article text
        text_parts = []

        for section in article.get("article_sections", []):

            for part in section.get("has_parts", []):

                if part.get("type") == "paragraph":

                    text_parts.append(
                        part.get("value", "")
                    )

        full_text = "\n".join(text_parts)

        processed = {

            "doc_id": article.get("identifier"),

            "title": article.get("name"),

            "abstract": article.get("abstract"),

            "description": article.get("description"),

            # ALL infobox fields
            "infobox": infobox_data,

            "categories": [
                c["name"]
                for c in article.get("categories", [])
            ],

            "article_text": full_text
        }

        outfile.write(
            json.dumps(processed, ensure_ascii=False) + "\n"
        )

print("Done.")