from . import (
    cleaned_text_to_sequence,
    english,
    korean,
)

language_module_map = {"EN": english, "KR": korean}


def count_bert_tokens(text: str, language: str, tokenizer) -> int:
    """Count alignment entries without converting tokens to phonemes."""
    norm_text = language_module_map[language].text_normalize(text)
    # Both G2P front ends return one entry per token, plus the start and end entries.
    return len(tokenizer.tokenize(norm_text)) + 2


def clean_text(text, language, tokenizer=None):
    language_module = language_module_map[language]
    norm_text = language_module.text_normalize(text)
    phones, tones, word2ph = language_module.g2p(norm_text, tokenizer=tokenizer)
    return norm_text, phones, tones, word2ph


def text_to_sequence(text, language, tokenizer=None):
    norm_text, phones, tones, word2ph = clean_text(text, language, tokenizer=tokenizer)
    return cleaned_text_to_sequence(phones, tones, language)
