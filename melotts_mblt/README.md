# melotts-mblt API Reference

## Introduction

MeloTTS is a **high-quality multi-lingual** text-to-speech library by [MIT](https://www.mit.edu/) and [MyShell.ai](https://myshell.ai).
`melotts-mblt` provides pre-quantized versions of MeloTTS models.

Currently supported languages include:

| Language | Link |
| --- | --- |
| English (American) | `mobilint/MeloTTS-English-v3-aries-rb` when available on `aries-rb`; [legacy](https://huggingface.co/mobilint/MeloTTS-English-v3) otherwise |
| Korean | `mobilint/MeloTTS-Korean-aries-rb` when available on `aries-rb`; [legacy](https://huggingface.co/mobilint/MeloTTS-Korean) otherwise |

## Usage

### Installation notes

Install the package:

```bash
pip install melotts-mblt
```

The package installs `unidic` and `nltk`. `unidic` requires downloading its dictionary once. Also, `nltk` requires downloading its resource once.
We prepared script for downloading needed files for `MeloTTS`.

```bash
melotts-mblt download
```

### WebUI

The WebUI supports muliple languages and voices. First, follow the installation steps. Then, simply run:

```bash
melotts-mblt ui
# Options: --host 0.0.0.0 --port 7860 --share
```

### CLI

You may use the MeloTTS CLI through `melotts-mblt tts`. Here are some examples:

**Read English text:**

```bash
melotts-mblt tts "Text to read" output.wav
```

**Specify a language:**

```bash
melotts-mblt tts "Text to read" output.wav --language EN_NEWEST
```

**Specify a speed:**

```bash
melotts-mblt tts "Text to read" output.wav --language EN_NEWEST --speed 1.5
melotts-mblt tts "Text to read" output.wav --speed 1.5
```

**Use a different language:**

```bash
melotts-mblt tts "text-to-speech 안녕하세요" kr.wav -l KR
```

**Load from a file:**

```bash
melotts-mblt tts file.txt out.wav --file
```

The full API documentation may be found using:

```bash
melotts-mblt tts --help
```

### Python API

#### English

```python
from melotts_mblt import TTS

# Speed is adjustable
speed = 1.0

# English 
text = "Did you ever hear a folk tale about a giant turtle?"
model = TTS(language='EN_NEWEST', device='cpu', trust_remote_code=True)
try:
    speaker_ids = model.hps.data.spk2id
    output_path = 'en-us.wav'
    model.tts_to_file(text, speaker_ids['EN-Newest'], output_path, speed=speed)
finally:
    model.dispose()  # release the NPU backends
```

#### Korean

```python
from melotts_mblt import TTS

# Speed is adjustable
speed = 1.0

text = "안녕하세요! 오늘은 날씨가 정말 좋네요."
model = TTS(language='KR', device='cpu', trust_remote_code=True)
try:
    speaker_ids = model.hps.data.spk2id
    output_path = 'kr.wav'
    model.tts_to_file(text, speaker_ids['KR'], output_path, speed=speed)
finally:
    model.dispose()  # release the NPU backends
```

#### Local bundle

To use a local copy of the `bucketed-v1` bundle without contacting the Hub or executing Hub code, pass its
`config.json` as `config_path` and set `local_files_only=True` and `trust_remote_code=False`. Keep the three MXQs,
`checkpoint.pth` and the `bert/` host assets beside that configuration. Pass the bundle's language (`EN_NEWEST` or
`KR`); a config that declares a top-level `language` (`EN` or `KR`) refuses another one. The host BERT files are
`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json` and `vocab.txt` unless the config lists
its own in `model.bert_files`. A bundle runs on the `model.target_device` its config declares (`aries-rb` by
default), with speaker 0 and `sdp_ratio=0.2` fixed by compilation. Synthesis chooses the smallest fitting bucket from each
MXQ’s input shapes for blank-inclusive phones and decoded frames, respectively. If none fits, split the text or
increase `speed` for a frame overflow.

The English bundle's MeloTTS checkpoint is derived from the MIT-licensed MeloTTS English v3 checkpoint, and its
BERT files and MXQ are derived from the Apache-2.0-licensed `google-bert/bert-base-uncased`. Those model notices
belong to the bundle; they do not change this Python package's source license.

## Original Authors

- [Wenliang Zhao](https://wl-zhao.github.io) at Tsinghua University
- [Xumin Yu](https://yuxumin.github.io) at Tsinghua University
- [Zengyi Qin](https://www.qinzy.tech) (project lead) at MIT and MyShell

### Citation

```bibtex
@software{zhao2024melo,
  author={Zhao, Wenliang and Yu, Xumin and Qin, Zengyi},
  title = {MeloTTS: High-quality Multi-lingual Multi-accent Text-to-Speech},
  url = {https://github.com/myshell-ai/MeloTTS},
  year = {2023}
}
```

## License

This part of package is under MIT License, which means it is free for both commercial and non-commercial use.
