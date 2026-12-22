import re


def validate(items, rows):
    if not isinstance(items, list):
        raise ValueError("Expected a list")
    for item in items:
        if not isinstance(item, dict) or any(
            not isinstance(item.get(key), str) or not item[key].strip()
            for key in ("text", "quote")
        ):
            raise ValueError("Invalid claim")
        i = item["source"]
        if type(i) != int or not 0 <= i < len(rows):
            raise ValueError("Unknown source")
        page, heading, body = rows[i]
        if not 1 <= page <= 28 or not heading:
            raise ValueError("Invalid page")
        # Reject introduced quantities even if the model supplied a valid source ID.
        numbers = lambda s: set(re.findall(r"\d+(?:\.\d+)?", s))
        if not numbers(item["text"]) <= numbers(item["quote"]):
            raise ValueError("Unsupported number")
        quote = " ".join(item["quote"].split())
        if len(quote) < 12 or quote not in " ".join(body.split()):
            raise ValueError("Unsupported quotation")
    return items
