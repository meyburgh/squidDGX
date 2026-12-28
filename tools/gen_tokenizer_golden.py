#!/usr/bin/env python3
"""Prints the golden pre-tokenizer splits embedded in tests/test_tokenizer_unicode.cpp, made by the
reference implementation (Hugging Face `tokenizers` < 1.0) from the model's own tokenizer.json:

    uv run --no-project --python 3.13 --with 'tokenizers<0.23' python tools/gen_tokenizer_golden.py <model dir>
"""
import json
import random
import sys

from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

SAMPLES = [
    "The quick brown fox's 1234 jumps; DON'T I'LL we'Re camelCaseHTTPServer 3.14159\n\n  indented\n\t\tcode();//x\n",
    "Её отец всё ещё живёт. Самолёт ПРИЛЕТЕЛ", "Привіт, її їжа є смачною, ґанок ЄВРОПА", "Tiếng Việt là ngôn ngữ chính thức ĐẾN",
    "Καλημέρα κόσμε, πώς είσαι; Ώρα ΕΛΛΆΔΑ", "ภาษาไทยเป็นภาษา ๑๒๓๔", "हिन्दी भारत की राजभाषा है। १२३४", "বাংলা ভাষা ১২৩৪", "தமிழ் மொழி", "తెలుగు భాష",
    "საქართველო ᲡᲐᲥ", "Հայաստան ԲԱՐԵՒ", "مرحبا، كيف حالك؟ ١٢٣٤", "שלום עולם, מה", "使用GPU加速推理。日本A㐀𠀀𠀁x", "テキスト・カタカナ「テスト」ー", "안녕하세요 ᄀᄁ세계",
    "x² + y² = ½ Ⅳ 𝑓(𝑥) µm ª º H₂O", "Hello 👋🏽 👨‍👩‍👧 ❤️ ok…\u200b done", "a  b\t\tc   \n  \n   d \r\n\r\n  e\u00a0f \u3000g   ",
    "!\u0301a !!\u0301x \u0301ABC !\u0301ABC", "ǅ ǅABC ʰABC ABʰC", "it'ſ X'S", "//\n/ a/b\r\n", "ሰላም ልዑል", "ⴰⵣⵓⵍ ᏣᎳᎩ ꮳꮃꭹ",
]


def main() -> None:
    spec = json.load(open(sys.argv[1] + "/tokenizer.json"))["pre_tokenizer"]["pretokenizers"][0]
    split = Split(Regex(spec["pattern"]["Regex"]), "isolated")
    random.seed(1)
    pool = "\u0301\u0903!ABab '\n/1使ʰǅ'sLéёỆ٣²"
    texts = SAMPLES + ["".join(random.choice(pool) for _ in range(24)) for _ in range(60)]

    def quote(s: str) -> str:
        return '"' + "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else "".join(f"\\{b:03o}" for b in c.encode()) for c in s) + '"'

    for t in texts:
        # pieces joined by the byte 0x01
        print("    " + quote("\x01".join(p for p, _ in split.pre_tokenize_str(t))) + ",")


if __name__ == '__main__':
    main()
