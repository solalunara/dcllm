import json
from datetime import datetime, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "messages" / "messages.json"
OUTPUT_PATH = PROJECT_ROOT / "messages" / "messages_grouped.json"
GROUP_WINDOW = timedelta(minutes=1)


def main():
    with INPUT_PATH.open(encoding="utf-8") as file:
        messages = json.load(file)

    if not isinstance(messages, list):
        raise ValueError(f"Expected a JSON array in {INPUT_PATH}")

    timestamped_messages = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Expected each message to be a JSON object")
        if not isinstance(message.get("Channel ID"), str):
            raise ValueError(f"Missing Channel ID for message {message.get('ID')}")
        if not isinstance(message.get("Contents"), str):
            raise ValueError(f"Expected string Contents for message {message.get('ID')}")

        try:
            timestamp = datetime.fromisoformat(message["Timestamp"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid Timestamp for message {message.get('ID')}") from error
        timestamped_messages.append((timestamp, message))

    timestamped_messages.sort(key=lambda item: item[0])
    groups = []
    current_group_by_channel = {}

    for timestamp, message in timestamped_messages:
        channel_id = message["Channel ID"]
        current_group = current_group_by_channel.get(channel_id)
        if (
            current_group is None
            or timestamp - current_group["last_timestamp"] > GROUP_WINDOW
        ):
            current_group = {
                "messages": [message],
                "last_timestamp": timestamp,
            }
            groups.append(current_group)
            current_group_by_channel[channel_id] = current_group
        else:
            current_group["messages"].append(message)
            current_group["last_timestamp"] = timestamp

    grouped_messages = []
    for group in groups:
        grouped_records = group["messages"]
        grouped_message = dict(grouped_records[0])
        grouped_message["Contents"] = "\n".join(
            message["Contents"] for message in grouped_records
        )
        grouped_message["Attachments"] = "\n".join(
            message["Attachments"]
            for message in grouped_records
            if message.get("Attachments")
        )
        if len(grouped_records) > 1:
            grouped_message["Message IDs"] = [
                message["ID"] for message in grouped_records
            ]
        grouped_messages.append(grouped_message)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(grouped_messages, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(
        f"Grouped {len(messages)} messages into {len(grouped_messages)} records "
        f"at {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
