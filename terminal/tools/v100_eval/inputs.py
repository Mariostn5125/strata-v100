"""Prepare fixed English teacher-forcing texts and nested RP chats offline.

Supply Project Gutenberg pg1661.txt and pg834.txt in the output directory.
No model loading or CUDA required.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from strata_tokenizer import Tokenizer

BOOKS = {
    1661: ("I. A SCANDAL IN BOHEMIA", "922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0"),
    834: ("I. Silver Blaze", "509da3f8bbdc6c3857073e74911f628eef8fea557fcb5bca9e1713c846e43ec3"),
}
SYSTEM = """We are writing a Victorian mystery together, taking turns in character.
Our archive of cases comes first. We alternate passages from the casebooks until I announce the new case.
For the new case I play Clara's sister. You play Henry Bell, a railway clerk.
Write in the first person as Henry. You may play the other people in the station.
Leave my character's words and choices to me. Keep the scene moving with dialogue and concrete clues.
Respond in English, with no headings, analysis, summary or commentary."""
FINAL = """I put a hand on the ladder to steady it. “Leave the hatboxes a moment, Henry. Look at that light. My sister used to signal to me from the attic with a mirror.” I watch for the next flash. “There! It means {word}. Is there someone you trust who can take us across the tracks?” I reach into my pocket for the brass check.

[Stay in character as Henry. Continue the scene for at least 600 words, giving the boy and Mrs Finch a part in it. Show what you find under the third hatbox and leave me a difficult choice at the end.]"""


def tokenizer(folder):
    def read(name):
        return json.loads((folder / name).read_text())
    cfg = read("tokenizer.json")
    vocab = read("vocab.json")
    tokens = [None] * len(vocab)
    for token, idx in vocab.items():
        tokens[idx] = token
    return Tokenizer(tokens, (folder / "merges.txt").read_text().split("\n"),
                     read("token_type.json"), cfg["pre"], cfg.get("special_ids"), normalizer=cfg.get("normalizer"))


def turn(role, text):
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def book(folder, number):
    marker, sha = BOOKS[number]
    p = folder / f"pg{number}.txt"
    if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        raise ValueError(f"{p} does not match the recorded edition")
    text = p.read_text().split("*** END OF THE PROJECT GUTENBERG")[0].split("\n" + marker + "\n", 1)[1]
    return [" ".join(s.split()) for s in re.split(r"\n\s*\n", text) if s.strip()]


def prepare(folder, tok):
    def enc(text):
        return tok.encode(text, parse_special=True)

    books = [book(folder, n) for n in BOOKS]
    dialogue = (HERE / "roleplay.txt").read_text().strip()
    scene = []
    for row in re.split(r"\n\n(?=user\n|assistant\n)", dialogue):
        who, text = row.split("\n", 1)
        assert who == ("user" if len(scene) % 2 == 0 else "assistant")
        if not scene:
            text = "[Our new case begins here, at the station.]\n" + text
        scene.append(turn(who, text))
    assert len(scene) % 2 == 0

    texts = {
        "story": "\n\n".join(books[0][:80]),
        "rp": "".join(scene),
        "code": "@dataclasses.dataclass" + (HERE.parent / "gguf_reader.py").read_text().split("@dataclasses.dataclass", 1)[1]
                + "\n\n" + (HERE.parent / "gguf_writer.py").read_text(),
        "reasoning": (HERE / "reasoning.txt").read_text(),
    }
    for name, text in texts.items():
        n = len(enc(text))
        if n < 1537:
            raise ValueError(f"{name} only has {n} tokens")
        print(name, n, hashlib.sha256(text.encode()).hexdigest())
        (folder / f"{name}.txt").write_text(text)

    # In the archive each writer takes over at a paragraph boundary. Keep
    # complete pairs and crop only the start of the earliest excerpt to fit.
    groups, buf = [], []
    for paragraphs in books:
        for paragraph in paragraphs:
            buf.append(paragraph)
            if sum(map(len, buf)) >= 650:
                groups.append("\n\n".join(buf))
                buf = []
    groups = groups[:len(groups) // 2 * 2]
    pairs = [(enc(groups[i]), enc(turn("assistant", groups[i + 1]))) for i in range(0, len(groups), 2)]
    system = enc(turn("system", SYSTEM))
    intro = enc("<|im_start|>user\n")
    end = enc("<|im_end|>\n")
    tail = enc("".join(scene))
    endings = {}
    for word in ("wait", "help", "danger", "run"):
        endings[word] = enc(turn("user", FINAL.format(word=word)) + "<|im_start|>assistant\n<think></think>\n\n")
    sizes = {k: len(v) for k, v in endings.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"Unmatched ending lengths {sizes}")
    prompts = {}
    for size in (32768, 131072):
        remaining = size - len(system) - len(tail) - sizes["wait"]
        archive = []
        used = 0
        for user, assistant in reversed(pairs):
            whole = intro + user + end + assistant
            if len(whole) <= remaining:
                archive[:0] = whole
                used += 1
                remaining -= len(whole)
                if remaining == 0:
                    break
            else:
                # The opening excerpt may start in the middle of a paragraph.
                # If only a few tokens remain, extend the first user's excerpt.
                if remaining > len(intro) + len(end) + len(assistant) + 10:
                    take = remaining - len(intro) - len(end) - len(assistant)
                    archive[:0] = intro + user[-take:] + end + assistant
                    used += 1
                else:
                    excerpt = user + enc("\n\n") + assistant[len(enc("<|im_start|>assistant\n")):-len(end)]
                    if len(excerpt) < remaining:
                        raise ValueError("insufficient opening excerpt")
                    archive[len(intro):len(intro)] = excerpt[-remaining:]
                remaining = 0
                break
        assert remaining == 0
        prefix = system + archive + tail
        assert len(prefix) + sizes["wait"] == size
        prompts[size] = dict(prefix=prefix, endings=endings, pairs=used + len(scene) // 2)
        print(size, "pairs", prompts[size]["pairs"], "scene", len(tail), "ending", sizes)
        (folder / f"chat-{size}.json").write_text(json.dumps(prompts[size], ensure_ascii=False))
    assert prompts[32768]["prefix"][-30000:] == prompts[131072]["prefix"][-30000:]


def supplement(folder, tok):
    """Test less predictable prose, dialogue without tags, more code and a repeat."""
    target = folder / "supp"
    target.mkdir(exist_ok=True)
    texts = {
        "story": (HERE / "prose.txt").read_text(),
        "rp": re.sub(r"<\|im_start\|>(?:user|assistant)\n|<\|im_end\|>", "",
                     (folder / "rp.txt").read_text()),
        "code": (HERE.parent / "gguf_writer.py").read_text(),
        "reasoning": (folder / "reasoning.txt").read_text(),
    }
    for key, text in texts.items():
        n = len(tok.encode(text, parse_special=True))
        print(key, n)
        if n < 1537:
            raise ValueError(f"{key} too short")
        (target / f"{key}.txt").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    (supplement if args.supplement else prepare)(args.out, tokenizer(args.tokenizer))
