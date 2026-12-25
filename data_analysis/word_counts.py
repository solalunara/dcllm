import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "messages" / "messages_incl_wordcount.json"
OUTPUT_PATH = PROJECT_ROOT / "data_analysis" / "word_counts.png"
CUMULATIVE_OUTPUT_PATH = PROJECT_ROOT / "data_analysis" / "cumulative_word_counts.png"


def main():
    with INPUT_PATH.open(encoding="utf-8") as file:
        messages = json.load(file)

    if not isinstance(messages, list):
        raise ValueError(f"Expected a JSON array in {INPUT_PATH}")

    word_counts = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Expected each message to be a JSON object")
        count = message.get("Word Count")
        if type(count) is not int:
            raise ValueError(f"Expected integer Word Count for message {message.get('ID')}")
        word_counts.append(count)

    if any(count < 0 for count in word_counts):
        raise ValueError("Word Count values must not be negative")

    positive_counts = [count for count in word_counts if count > 0]
    zero_count = len(word_counts) - len(positive_counts)
    max_count = max(positive_counts, default=1)
    bins = np.geomspace(0.5, max_count + 0.5, num=51)

    figure, axis = plt.subplots(figsize=(10, 6))
    if positive_counts:
        axis.hist(positive_counts, bins=bins)
    else:
        axis.set_xlim(0.5, 1.5)
        axis.set_ylim(1, 10)
        axis.text(0.5, 0.5, "No positive word counts", ha="center", va="center")

    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(
        title="Word Counts in Grouped Messages (Log-Log)",
        xlabel="Word count",
        ylabel="Number of messages",
    )
    axis.text(
        0.02,
        0.98,
        f"Zero-count messages omitted: {zero_count}",
        transform=axis.transAxes,
        va="top",
    )
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi=150)
    plt.close(figure)
    print(f"Saved word-count histogram for {len(word_counts)} messages to {OUTPUT_PATH}")

    figure, axis = plt.subplots(figsize=(10, 6))
    if word_counts:
        counts_by_word_count = Counter(positive_counts)
        cumulative_count = zero_count
        x_values = [0.5]
        percentages = [cumulative_count / len(word_counts) * 100]

        for count in sorted(counts_by_word_count):
            cumulative_count += counts_by_word_count[count]
            x_values.append(count)
            percentages.append(cumulative_count / len(word_counts) * 100)

        x_values.append(max_count + 0.5)
        percentages.append(cumulative_count / len(word_counts) * 100)
    else:
        x_values = [0.5, 1.5]
        percentages = [0, 0]
        axis.text(0.5, 0.5, "No messages", ha="center", va="center")

    axis.step(x_values, percentages, where="post")
    axis.set_xscale("log")
    axis.set(
        title="Cumulative Word Count Distribution",
        xlabel="Word count threshold",
        ylabel="Messages at or below threshold (%)",
        ylim=(0, 100),
        yticks=range(0, 101, 10),
    )
    axis.text(
        0.02,
        0.98,
        f"Zero-count messages included: {zero_count}",
        transform=axis.transAxes,
        va="top",
    )
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(CUMULATIVE_OUTPUT_PATH, dpi=150)
    plt.close(figure)
    print(f"Saved cumulative word-count plot to {CUMULATIVE_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
