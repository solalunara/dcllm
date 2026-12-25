PYTHON ?= python3

SOURCE_MESSAGES := $(sort $(wildcard messages/*/messages.json))

.PHONY: all train
all: messages/messages_filtered.json
all: messages/messages_removed.json
all: data_analysis/word_counts.png
all: data_analysis/cumulative_word_counts.png

train: messages/messages_filtered.json
	.venv/bin/python training/finetune_from_messages.py

messages/messages.json: data_analysis/merge_messages.py $(SOURCE_MESSAGES)
	$(PYTHON) data_analysis/merge_messages.py

messages/messages_grouped.json: data_analysis/group_messages.py messages/messages.json
	$(PYTHON) data_analysis/group_messages.py

messages/messages_incl_wordcount.json: data_analysis/add_word_count.py messages/messages_grouped.json
	$(PYTHON) data_analysis/add_word_count.py

messages/messages_filtered.json messages/messages_removed.json &: data_analysis/filter_messages.py messages/messages_incl_wordcount.json
	$(PYTHON) data_analysis/filter_messages.py

data_analysis/word_counts.png data_analysis/cumulative_word_counts.png &: data_analysis/word_counts.py messages/messages_filtered.json
	$(PYTHON) data_analysis/word_counts.py
