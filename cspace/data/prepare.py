"""Build a frozen task directory: download a corpus subset, train a small BPE
tokenizer on training documents only, tokenize train/dev/confirm splits, and
write task.json with file hashes.

Documents are separated by an end-of-text token. Held-out documents that also
appear verbatim in the training subset are dropped.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..hashing import sha256_file

EOT = "<|eot|>"

CORPORA = {
    # Short children's stories; cheap debugging corpus.
    "tinystories": dict(path="roneneldan/TinyStories", name=None, text="text",
                        train_split="train", heldout_split="validation"),
    # Educational web text; longer documents with more long-range structure.
    "fineweb-edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", text="text",
                        train_split="train", heldout_split=None),
}


def _bucket(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 1000


def _stream(spec: dict, split: str):
    from datasets import load_dataset

    ds = load_dataset(spec["path"], spec["name"], split=split, streaming=True)
    for row in ds:
        text = (row.get(spec["text"]) or "").strip()
        if text:
            yield text


def collect_documents(corpus: str, train_docs: int, heldout_docs: int):
    """Return dict split -> list[str]."""
    spec = CORPORA[corpus]
    splits = {"train": [], "dev": [], "confirm": []}

    if spec["heldout_split"] is not None:
        for text in _stream(spec, spec["train_split"]):
            splits["train"].append(text)
            if len(splits["train"]) >= train_docs:
                break
        train_hashes = {hashlib.sha256(t.encode()).digest() for t in splits["train"]}
        n = 0
        for text in _stream(spec, spec["heldout_split"]):
            if hashlib.sha256(text.encode()).digest() in train_hashes:
                continue
            splits["dev" if _bucket(text) < 500 else "confirm"].append(text)
            n += 1
            if n >= heldout_docs:
                break
    else:
        # Single-split corpus: assign held-out documents by content hash.
        half = heldout_docs // 2
        for text in _stream(spec, spec["train_split"]):
            b = _bucket(text)
            if b < 5:
                if len(splits["confirm"]) < half:
                    splits["confirm"].append(text)
            elif b < 10:
                if len(splits["dev"]) < half:
                    splits["dev"].append(text)
            elif len(splits["train"]) < train_docs:
                splits["train"].append(text)
            if (len(splits["train"]) >= train_docs and len(splits["dev"]) >= half
                    and len(splits["confirm"]) >= half):
                break
    return splits


def train_tokenizer(docs, vocab_size: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=False,
    )
    tok.train_from_iterator(docs, trainer=trainer, length=len(docs))
    return tok


def encode_split(tok, docs, eot_id: int, chunk: int = 10_000) -> np.ndarray:
    parts = []
    for i in range(0, len(docs), chunk):
        for enc in tok.encode_batch(docs[i : i + chunk]):
            parts.append(np.asarray(enc.ids + [eot_id], dtype=np.uint16))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)


def prepare(corpus: str, out_dir, train_docs: int, heldout_docs: int, vocab_size: int,
            context_length: int, batch_size: int, tokenizer_docs: int, log=print) -> Path:
    if vocab_size >= 65536:
        raise ValueError("vocab_size must fit in uint16")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    log(f"collecting documents from {corpus} ...")
    splits = collect_documents(corpus, train_docs, heldout_docs)
    log("  " + ", ".join(f"{k}={len(v)} docs" for k, v in splits.items()) + f" ({time.time() - t0:.0f}s)")

    log(f"training BPE tokenizer (vocab {vocab_size}) on {min(tokenizer_docs, len(splits['train']))} train docs ...")
    tok = train_tokenizer(splits["train"][:tokenizer_docs], vocab_size)
    eot_id = tok.token_to_id(EOT)
    tok_path = out / "tokenizer.json"
    tok.save(str(tok_path))

    files = {}
    for split, docs in splits.items():
        arr = encode_split(tok, docs, eot_id)
        path = out / f"{split}.bin"
        arr.tofile(path)
        files[split] = {"path": path.name, "sha256": sha256_file(path), "tokens": int(arr.size),
                        "documents": len(docs)}
        log(f"  {split}: {arr.size:,} tokens")

    spec = {
        "corpus": corpus,
        "source": {k: v for k, v in CORPORA[corpus].items()},
        "vocab_size": tok.get_vocab_size(),
        "eot_id": eot_id,
        "context_length": context_length,
        "batch_size": batch_size,
        "tokenizer": {"path": tok_path.name, "sha256": sha256_file(tok_path)},
        "files": files,
        "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "task.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    log(f"wrote {out / 'task.json'} ({time.time() - t0:.0f}s total)")
    return out
