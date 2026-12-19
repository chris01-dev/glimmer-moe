"""Calibration / held-out data: prose, code, and the model's own chat-formatted output.

Everything is stored as "batches": ``(ids, mask)`` with ``ids`` (B, T) token ids and ``mask`` (B, T) marking the
positions that count (statistics are collected there, agreement is measured there).  Text rows start with BOS
(not counted).  Chat rows are the chat-templated prompt followed by the model's greedy output; only the output counts.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

from .util import clean_wikitext

# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
GENERAL = [
    "how a heat pump works", "why the sky is blue", "the causes of the French Revolution", "how vaccines train the immune system",
    "what inflation is and why it happens", "how a transistor works", "the water cycle", "how airplanes generate lift",
    "the difference between weather and climate", "how the stock market works", "why the Roman Empire fell",
    "how photosynthesis works", "what a black hole is", "how public-key cryptography works", "the theory of plate tectonics",
    "how a refrigerator works", "what causes ocean tides", "how the human heart pumps blood", "the history of the printing press",
    "how neural networks learn", "what a recession is", "how GPS determines your position", "the life cycle of a star",
    "how antibiotics work and why resistance develops", "the rules of chess", "how bread rises", "what DNA is and how it is copied",
    "how a bill becomes law in a parliamentary system", "why leap years exist", "how noise-cancelling headphones work",
    "the difference between a virus and a bacterium", "how compound interest works", "what causes earthquakes",
    "how a search engine ranks pages", "the history of the bicycle", "how batteries store energy", "why we dream",
    "how the internet routes packets", "what makes a good scientific experiment", "how a suspension bridge carries load",
    "the main ideas of Stoic philosophy", "how tides are used to generate electricity", "what a database index is",
    "how the eye focuses light", "why some materials conduct electricity",
]
GENERAL_TEMPLATES = [
    "Explain {x} in simple terms.",
    "Write a short overview of {x} for a curious teenager.",
    "What are the three most important things to understand about {x}?",
]
CODING = [
    "a Python function that checks whether a string is a palindrome, ignoring punctuation and case",
    "a Python class implementing a least-recently-used cache with get and put",
    "a JavaScript function that debounces another function",
    "a SQL query that returns the top three customers by total order value",
    "a Python function that merges overlapping intervals",
    "a Rust function that counts word frequencies in a string",
    "a Bash script that renames all .txt files in a folder to .md",
    "a Python generator that yields prime numbers",
    "a C function that reverses a singly linked list in place",
    "a TypeScript type and function for a simple event emitter",
    "a Python function that parses a CSV line with quoted fields",
    "a Go function that reads a file line by line and counts the lines",
    "a Python decorator that retries a function with exponential backoff",
    "a Java method that performs binary search on a sorted array",
    "a Python function that flattens an arbitrarily nested list",
    "a regular expression that matches ISO 8601 dates, with a short Python usage example",
    "a Python script that walks a directory tree and reports the ten largest files",
    "a JavaScript function that deep-clones a plain object",
    "a Python implementation of Dijkstra's shortest path algorithm",
    "a C++ function that removes duplicates from a vector while keeping order",
    "a Python function that converts Roman numerals to integers",
    "a small Python command-line tool that converts temperatures between Celsius and Fahrenheit",
    "a Python function that computes the Levenshtein distance between two strings",
    "a JavaScript function that groups an array of objects by a key",
    "a Python context manager that times a block of code",
    "a SQL schema for a simple blog with users, posts and comments",
    "a Python function that validates an email address without regular expressions",
    "a Rust struct and impl for a 2D vector with addition and dot product",
    "a Python function that returns the n-th Fibonacci number using memoization",
    "a unit test in pytest for a function that slugifies titles",
    "a Python function that rotates a square matrix by 90 degrees in place",
    "a JavaScript promise-based sleep function and an example of using it in a loop",
    "a Python function that finds the longest common prefix of a list of strings",
    "a Go HTTP handler that returns the current time as JSON",
    "a Python function that balances parentheses checking for (), [] and {}",
    "a C function that converts a string to an integer with overflow checking",
    "a Python dataclass for a bank account with deposit and withdraw methods",
    "a shell one-liner that finds the most common words in a text file, with an explanation",
    "a Python function that performs run-length encoding and decoding",
    "a JavaScript function that throttles calls to at most once per interval",
]
CODING_TEMPLATES = ["Write {x}.", "Write {x}, then explain briefly how it works."]
MISC = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Write a polite email asking a colleague to review a document by Friday.",
    "Give me a week-long meal plan for a vegetarian on a budget.",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "Compare electric cars and petrol cars: list pros and cons of each.",
    "Translate 'Where is the nearest train station?' into French, Spanish and German, and explain any differences.",
    "A train leaves at 9:40 and arrives at 13:05. How long is the journey? Show your reasoning.",
    "Write a product description for a reusable stainless steel water bottle.",
    "Suggest five names for a small bakery and explain each choice.",
    "What should I consider before adopting a dog?",
    "Write a haiku about autumn rain and then explain its imagery.",
    "If a rectangle has a perimeter of 30 cm and its length is twice its width, what is its area? Explain.",
    "Draft a short speech thanking volunteers at a community event.",
    "Give me a beginner's training plan for running 5 km in eight weeks.",
    "Explain the difference between 'affect' and 'effect' with examples.",
    "Write a limerick about a cat who loves spreadsheets.",
    "List the steps to change a flat bicycle tyre.",
    "What are good strategies for learning a new language as an adult?",
    "Write a cover letter opening paragraph for a junior data analyst position.",
    "Describe a sunset over the sea in the style of a nature documentary narrator.",
    "I have eggs, spinach, rice and cheese. What can I cook? Give one recipe.",
    "Explain how to read a balance sheet to someone with no finance background.",
    "Three friends split a bill of 87 euros; one pays 12 euros more than each of the others. How much does each pay?",
    "Write a dialogue between a customer and a support agent about a delayed parcel.",
    "Give feedback on this sentence and rewrite it: 'Me and him goes to the store yesterday for buy milk.'",
]

# Prompts for the chain runs (never used for calibration or the agreement tables).
CHAIN_PROMPTS = [
    "Explain how a heat exchanger works and where it is used.",
    "Write a Python function that returns the k most frequent words in a text, with a short docstring.",
    "What were the main consequences of the invention of the steam engine?",
    "Write a JavaScript function that checks whether two strings are anagrams.",
    "Describe how a bill of materials is used in manufacturing.",
    "Write a short story about a robot learning to paint.",
    "Explain the difference between TCP and UDP.",
    "Write a SQL query to find employees who earn more than their managers, and explain it.",
    "How do solar panels turn sunlight into electricity?",
    "Write a Python class for a stack with push, pop and peek, including error handling.",
    "Give three tips for giving a good presentation and explain each.",
    "A shop sells pens at 3 for 2 euros. How much do 18 pens cost? Show the steps.",
    "Explain what a binary search tree is and how insertion works.",
    "Write a C function that computes the greatest common divisor of two integers.",
    "Summarize the causes and effects of the Dust Bowl in the 1930s.",
    "Write a polite message declining a meeting invitation and proposing another time.",
    "What is the difference between a list and a tuple in Python? Give examples.",
    "Explain how the moon causes tides on Earth.",
    "Write a Rust function that returns the sum of the even numbers in a slice.",
    "Describe the process of making cheese, step by step.",
    "Write a Bash script that backs up a directory into a dated tar.gz archive.",
    "What is machine learning? Explain with an everyday example.",
    "Write a recipe for a simple tomato soup.",
    "Explain what a hash table is and why lookups are fast.",
]


def calibration_prompts(seed: int = 0):
    """(calibration prompts, held-out prompts): disjoint, shuffled, deterministic."""
    ps = [t.format(x=x) for x in GENERAL for t in GENERAL_TEMPLATES]
    ps += [t.format(x=x) for x in CODING for t in CODING_TEMPLATES]
    ps += MISC
    random.Random(seed).shuffle(ps)
    held = ps[-32:]
    return ps[:-32], held


# --------------------------------------------------------------------------- #
# Text sources
# --------------------------------------------------------------------------- #
def wikitext(split: str) -> str:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return clean_wikitext("".join(ds["text"]))


def stdlib_code(which: int, max_chars_per_file: int = 12000) -> str:
    """Source code that ships with Python: the standard library (Python) and its C headers.

    ``which`` = 0 or 1 picks every other file, so calibration and held-out code come from different files.
    """
    base = Path(sys.base_prefix)
    files = sorted((base / "Lib").glob("*.py")) + sorted((base / "include").glob("*.h"))
    files = [f for f in files if f.stat().st_size > 3000]
    out = []
    for f in files[which::2]:
        try:
            out.append(f.read_text(encoding="utf-8")[:max_chars_per_file])
        except UnicodeDecodeError:
            continue
    random.Random(which).shuffle(out)
    return "\n\n".join(out)


def text_rows(tok, text: str, n_rows: int, seq_len: int = 256):
    """(ids, mask) rows of ``seq_len`` tokens: BOS + text; the BOS position is not counted."""
    ids = tok(text[: n_rows * seq_len * 8], add_special_tokens=False)["input_ids"]
    body = seq_len - 1
    n = min(n_rows, len(ids) // body)
    rows = torch.tensor(ids[: n * body], dtype=torch.long).view(n, body)
    rows = torch.cat([torch.full((n, 1), tok.bos_token_id, dtype=torch.long), rows], 1)
    mask = torch.ones_like(rows, dtype=torch.bool)
    mask[:, 0] = False
    return rows, mask


def chat_prompt(tok, text: str) -> torch.Tensor:
    enc = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
    return enc["input_ids"][0]


@torch.no_grad()
def generate_greedy(model, tok, prompts, max_new_tokens: int, batch: int = 24, eos=(200001, 200008), pad: int = 200018, log=None):
    """Greedy continuations for chat prompts, batched with left padding. Returns [(prompt_ids, output_ids)].

    Only the last position goes through the output head (the head is the one big per-position cost).
    """
    dev = model.get_input_embeddings().weight.device
    core, head = model.model, model.get_output_embeddings()
    eos_t = torch.tensor(list(eos), device=dev)
    enc = [chat_prompt(tok, p) for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))  # similar lengths together: little padding
    res = [None] * len(enc)
    for b0 in range(0, len(order), batch):
        idx = order[b0 : b0 + batch]
        L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, L - len(enc[i]) :] = enc[i]
            att[r, L - len(enc[i]) :] = 1
        att = att.to(dev)
        out = core(input_ids=ids.to(dev), attention_mask=att, use_cache=True)
        new, done = [], torch.zeros(len(idx), dtype=torch.bool, device=dev)
        for _ in range(max_new_tokens):
            nxt = head(out.last_hidden_state[:, -1]).argmax(-1)  # the logit soft-cap is monotonic: same argmax
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            new.append(nxt)
            done |= torch.isin(nxt, eos_t)
            if bool(done.all()):
                break
            att = torch.cat([att, att.new_ones(len(idx), 1)], 1)
            out = core(input_ids=nxt[:, None], attention_mask=att, cache=out.cache, use_cache=True)
        new = torch.stack(new, 1).cpu()
        for r, i in enumerate(idx):
            row = new[r]
            stop = [j for j, t in enumerate(row.tolist()) if t in eos]
            res[i] = (enc[i], row[: stop[0] + 1] if stop else row)
        if log:
            log(f"  generated {min(b0 + batch, len(order))}/{len(order)} chats")
    return res


def chat_batches(samples, batch: int = 8, pad: int = 200018):
    """Right-padded (ids, mask) batches from [(prompt_ids, output_ids)]; mask marks the generated tokens."""
    samples = sorted(samples, key=lambda s: len(s[0]) + len(s[1]))
    out = []
    for b0 in range(0, len(samples), batch):
        part = samples[b0 : b0 + batch]
        T = max(len(p) + len(o) for p, o in part)
        ids = torch.full((len(part), T), pad, dtype=torch.long)
        mask = torch.zeros((len(part), T), dtype=torch.bool)
        for r, (p, o) in enumerate(part):
            ids[r, : len(p)] = p
            ids[r, len(p) : len(p) + len(o)] = o
            mask[r, len(p) : len(p) + len(o)] = True
        out.append((ids, mask))
    return out


def row_batches(rows, mask, batch: int = 8):
    return [(rows[i : i + batch], mask[i : i + batch]) for i in range(0, rows.shape[0], batch)]


def take(batches, n_tokens: int, start: int = 0):
    """Consecutive batches from ``start`` holding at least ``n_tokens`` counted tokens -> (batches, next start)."""
    got, i = 0, start
    while i < len(batches) and got < n_tokens:
        got += int(batches[i][1].sum())
        i += 1
    return batches[start:i], i


def counted(batches) -> int:
    return sum(int(m.sum()) for _, m in batches)
