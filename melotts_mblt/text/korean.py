# Convert Japanese text to phonemes which is
# compatible with Julius https://github.com/julius-speech/segmentation-kit

# Suppress warnings about regex deprecation
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=SyntaxWarning)

import re
from functools import lru_cache
from importlib.metadata import version

from anyascii import anyascii
from g2pkk import G2p as OriginalG2p
from jamo import hangul_to_jamo
import re, sys, importlib
import subprocess

from . import punctuation
from .ko_dictionary import english_dictionary, etc_dictionary


class G2p(OriginalG2p):
    def __init__(self) -> None:
        super().__init__()
        # In g2pkk 0.1.2 the table is private and applied in order via re.sub.
        # Keep the compiled patterns so the stdlib regex cache cannot evict them.
        if version("g2pkk") == "0.1.2":
            self.table = [(re.compile(pattern), replacement, rules) for pattern, replacement, rules in self.table]

    def check_mecab(self):
        spam_spec = importlib.util.find_spec("mecab")
        non_found = spam_spec is None
        if non_found:
            print(f'you have to install python-mecab-ko. install it...')
            p = subprocess.Popen([sys.executable, "-m", "pip", "install", 'python-mecab-ko'])
            p.wait()


    def get_mecab(self):
        try:
            m = self.load_module_func('mecab')
            return m.MeCab()
        except Exception as e:
            print(f'you have to install python-mecab-ko. "pip install python-mecab-ko"')


def normalize(text):
    text = text.strip()
    text = re.sub(
        "[⺀-⺙⺛-⻳⼀-⿕々〇〡-〩〸-〺〻㐀-䶵一-鿃豈-鶴侮-頻並-龎]", "", text
    )
    text = normalize_with_dictionary(text, etc_dictionary)
    text = normalize_english(text)
    text = text.lower()
    return text


def normalize_with_dictionary(text, dic):
    if any(key in text for key in dic.keys()):
        pattern = re.compile("|".join(re.escape(key) for key in dic.keys()))
        return pattern.sub(lambda x: dic[x.group()], text)
    return text


def normalize_english(text):
    def fn(m: re.Match[str]) -> str:
        word = m.group()
        if word in english_dictionary:
            return english_dictionary.get(word)  # type: ignore
        return word

    text = re.sub("([A-Za-z]+)", fn, text)
    return text


g2p_kr = None


def _hangeul_phonemes(g2p: G2p, text: str) -> str:
    return "".join(hangul_to_jamo(g2p(normalize(text))))


# Keep the full G2P rules and the original token group boundary. Key by engine
# as well as text so a replacement dictionary/engine cannot reuse old results.
_cached_hangeul_phonemes = lru_cache(maxsize=4096)(_hangeul_phonemes)


def korean_text_to_phonemes(text, character: str = "hangeul") -> str:
    """

    The input and output values look the same, but they are different in Unicode.

    example :

        input = '하늘' (Unicode : \ud558\ub298), (하 + 늘)
        output = '하늘' (Unicode :\u1112\u1161\u1102\u1173\u11af), (ᄒ + ᅡ + ᄂ + ᅳ + ᆯ)

    """
    global g2p_kr  # pylint: disable=global-statement
    if g2p_kr is None:
        warnings.filterwarnings("ignore", category=UserWarning)
        
        g2p_kr = G2p()

    if character == "english":
        text = normalize(text)
        text = g2p_kr(text)
        text = anyascii(text)
        return text

    # WordPiece groups are short; avoid retaining arbitrarily long API inputs.
    if len(text) <= 64:
        return _cached_hangeul_phonemes(g2p_kr, text)
    return _hangeul_phonemes(g2p_kr, text)


def text_normalize(text):
    # res = unicodedata.normalize("NFKC", text)
    # res = japanese_convert_numbers_to_words(res)
    # # res = "".join([i for i in res if is_japanese_character(i)])
    # res = replace_punctuation(res)
    text = normalize(text)
    return text


def distribute_phone(n_phone, n_word):
    phones_per_word = [0] * n_word
    for task in range(n_phone):
        min_tasks = min(phones_per_word)
        min_index = phones_per_word.index(min_tasks)
        phones_per_word[min_index] += 1
    return phones_per_word


def g2p(norm_text, tokenizer=None):
    tokenized = tokenizer.tokenize(norm_text)
    phs = []
    ph_groups = []
    for t in tokenized:
        if not t.startswith("#"):
            ph_groups.append([t])
        else:
            ph_groups[-1].append(t.replace("#", ""))
    word2ph = []
    for group in ph_groups:
        text = ""
        for ch in group:
            text += ch
        if text == "[UNK]":
            phs += ["_"]
            word2ph += [1]
            continue
        elif text in punctuation:
            phs += [text]
            word2ph += [1]
            continue
        # import pdb; pdb.set_trace()
        # phonemes = japanese_text_to_phonemes(text)
        # text = g2p_kr(text)
        phonemes = korean_text_to_phonemes(text)
        # import pdb; pdb.set_trace()
        # # phonemes = [i for i in phonemes if i in symbols]
        # for i in phonemes:
        #     assert i in symbols, (group, norm_text, tokenized, i)
        phone_len = len(phonemes)
        word_len = len(group)

        aaa = distribute_phone(phone_len, word_len)
        assert len(aaa) == word_len
        word2ph += aaa

        phs += phonemes
    phones = ["_"] + phs + ["_"]
    tones = [0 for i in phones]
    word2ph = [1] + word2ph + [1]
    assert len(word2ph) == len(tokenized) + 2
    return phones, tones, word2ph
