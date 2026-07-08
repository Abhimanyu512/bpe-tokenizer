# BPE Tokenizer

A small Python implementation of byte-pair encoding tokenizers. The repo includes a simple byte-level BPE tokenizer, a regex-pre-tokenized variant, and a GPT-4-compatible tokenizer that recovers merge rules from `tiktoken`'s `cl100k_base` encoding.

This project is useful for learning how BPE tokenization works, experimenting with tokenizer training, and comparing a local implementation against OpenAI's GPT-4 tokenizer behavior.
