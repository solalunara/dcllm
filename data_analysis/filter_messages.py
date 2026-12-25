import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "messages" / "messages_incl_wordcount.json"
OUTPUT_PATH = PROJECT_ROOT / "messages" / "messages_filtered.json"
REMOVED_PATH = PROJECT_ROOT / "messages" / "messages_removed.json"

REMOVE_PHRASES = []
CENSOR_PHRASES = []
REPLACE_PHRASES = []
CENSOR_TEXT = "[CENSORED]"


def compile_phrase(phrase):
    if not phrase:
        raise ValueError("Filter phrases must not be empty")
    return re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.IGNORECASE)


def main():
    with INPUT_PATH.open(encoding="utf-8") as file:
        messages = json.load(file)

    if not isinstance(messages, list):
        raise ValueError(f"Expected a JSON array in {INPUT_PATH}")

    remove_patterns = [compile_phrase(phrase) for phrase in REMOVE_PHRASES]
    censor_patterns = [compile_phrase(phrase) for phrase in CENSOR_PHRASES]
    replace_patterns = [
        (compile_phrase(phrase), replacement)
        for phrase, replacement in REPLACE_PHRASES
    ]

    filtered_messages = []
    removed_messages = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Expected each message to be a JSON object")

        contents = message.get("Contents", "")
        if not isinstance(contents, str):
            raise ValueError(f"Expected string Contents for message {message.get('ID')}")

        if any(pattern.search(contents) for pattern in remove_patterns):
            removed_messages.append(message)
            continue

        for pattern, replacement in replace_patterns:
            contents = pattern.sub(lambda _match: replacement, contents)
        for pattern in censor_patterns:
            contents = pattern.sub(lambda _match: CENSOR_TEXT, contents)

        message["Contents"] = contents
        if "Word Count" in message:
            message["Word Count"] = contents.count(" ") + 1 if contents else 0
        filtered_messages.append(message)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(filtered_messages, file, ensure_ascii=False, indent=2)
        file.write("\n")

    with REMOVED_PATH.open("w", encoding="utf-8") as file:
        json.dump(removed_messages, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(
        f"Wrote {len(filtered_messages)} retained and {len(removed_messages)} "
        f"removed messages to {OUTPUT_PATH} and {REMOVED_PATH}"
    )


if __name__ == "__main__":
    main()
