import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MESSAGES_PATH = PROJECT_ROOT / "messages" / "messages_grouped.json"
OUTPUT_PATH = PROJECT_ROOT / "messages" / "messages_incl_wordcount.json"


def main():
    with MESSAGES_PATH.open(encoding="utf-8") as file:
        messages = json.load(file)

    if not isinstance(messages, list):
        raise ValueError(f"Expected a JSON array in {MESSAGES_PATH}")

    for message in messages:
        contents = message.get("Contents", "")
        if not isinstance(contents, str):
            raise ValueError(f"Expected string Contents for message {message.get('ID')}")
        message["Word Count"] = (
            contents.count(" ") + contents.count("\n") + 1 if contents else 0
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(messages, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(f"Added Word Count to {len(messages)} messages in {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
