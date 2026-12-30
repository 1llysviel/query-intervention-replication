"""Synthetic CPU check only. Never imported by the model path."""

import itertools, re
from types import SimpleNamespace as NS
import dev_generation as g


class Fake:
    def __init__(self, cfg):
        self.bos = list(cfg.bos)
        self.tokens = {}
        self.reverse = {}
        self.words = {}
        for word in itertools.product("ab", repeat=4):
            self.add(" " + "".join(word), True)
        for word in itertools.product("ab", repeat=3):
            self.add(" " + "".join(word), True)
        for part in (
            "ABC",
            "ABD",
            "ACD",
            "AAA",
            "AAB",
            "BCD",
            "BAA",
            "AAC",
            "CA",
            "DA",
            "BD",
            "CD",
            "AC",
            "AD",
            "BC",
            "CC",
            "DC",
        ):
            self.add(part, True)
        for word in itertools.product("ab", repeat=5):
            self.add(" " + "".join(word), True)
        for item in (
            "AA",
            "AB",
            "A",
            "B",
            "C",
            "D",
            " a",
            " aa",
            " aaa",
            " aaaaA",
            "aaaAA",
            "aaAA",
            "aAA",
            "a",
            "b",
            "aa",
            "aaa",
            "aA",
            "aaA",
            "aaaA",
        ):
            self.add(item, True)
        for symbol in (" The", " is", ".", " Answer", ":", *"4567#!?"):
            self.add(symbol)
        for value in g.COLORS:
            for s in (value, value.capitalize()):
                self.add(" " + s)

    def get_vocab(self, with_added_tokens):
        assert not with_added_tokens
        return self.words

    def add(self, v, word=False):
        if v in self.tokens:
            return
        k = len(self.tokens) + 1
        self.tokens[v] = k
        self.reverse[k] = v
        if word:
            self.words[v] = k

    def encode(self, text, add_special_tokens):
        out = self.bos.copy() if add_special_tokens else []
        pos = 0
        while pos < len(text):
            if text[pos] == " ":
                part = re.match(" [a-zA-Z]+", text[pos:])[0]
            else:
                part = text[pos]
            if re.fullmatch(" [ab]{5}[A-D]", part):
                parts = [part[:-1], part[-1]] if part[1] == "a" else [part[:-2], part[-2], part[-1]]
            elif re.fullmatch(" [ab]{4}[A-D]{2}", part):
                rest = part[-2:]
                parts = [part[:-2]] + ([rest] if rest in self.tokens else list(rest))
            elif re.fullmatch(" [ab]{3}[A-D]{3}", part):
                rest = part[4:]
                parts = [part[:4]] + (
                    [rest]
                    if rest in self.tokens
                    else ([rest[0], rest[1:]] if rest[1:] in self.tokens else list(rest))
                )
            else:
                parts = [part]
            out.extend(self.tokens[x] for x in parts)
            pos += len(part)
        return NS(ids=out, overflowing=False)

    def decode(self, ids, skip_special_tokens=False):
        assert not skip_special_tokens
        return "".join(self.reverse[i] for i in ids)
