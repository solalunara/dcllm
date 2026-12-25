import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MESSAGES_DIR = PROJECT_ROOT / "messages"
OUTPUT_PATH = MESSAGES_DIR / "messages.json"


def main():
    source_files = sorted(
        path
        for path in MESSAGES_DIR.rglob("messages.json")
        if path != OUTPUT_PATH
    )
    merged_messages = []

    for source_file in source_files:
        with source_file.open(encoding="utf-8") as file:
            messages = json.load(file)
        if not isinstance(messages, list):
            raise ValueError(f"Expected a JSON array in {source_file}")
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError(f"Expected message objects in {source_file}")
            merged_message = dict(message)
            merged_message["Channel ID"] = source_file.parent.name
            merged_messages.append(merged_message)

    merged_messages.sort(key=lambda message: message.get("Timestamp", ""))

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(merged_messages, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(
        f"Merged {len(merged_messages)} messages from "
        f"{len(source_files)} files into {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
