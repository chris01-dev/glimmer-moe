# Lazy-KV outputs next to plain greedy decoding

Three prompts of the 20-prompt benchmark, 128 new tokens each, decoded with special tokens kept. "Plain greedy" is the full model on its own; drafter + full gives the same text. The numbers are from `results/audit_lazykv_125.json`: the share of tokens that are the full model's top token given the text before them, and the NLL per token under the full model.

## Prompt 0: Explain how a heat exchanger works and where it is used.

**Plain greedy** (top-1 agreement 100.0%, NLL 0.279)

```text
 to=self<|message|>We need to explain how a heat exchanger works and where it is used.

Probably user wants a general explanation. Should be thorough, accessible? Possibly for student? Not specified level. Provide explanation: definition, principle, types, applications.

We should structure answer: What is heat exchanger? Principle of heat transfer: conduction, convection. No mixing of fluids. Hot fluid to cold fluid.

Types: Shell and tube, plate, finned tube, cross-flow, counter-flow, parallel flow, regenerative, recuperative, etc.

How it works: step by step.

Where used: HVAC, power plants, automotive (radi
```

**Lazy-KV, 12.5% of experts, the sweep's "max speed" setting** (top-1 agreement 96.1%, NLL 0.377)

```text
 to=self<|message|>We need to explain how a heat exchanger works and where it is used.

Probably user wants explanation. Should be thorough, accessible? Possibly for student? Provide principles, types, applications, examples.

We should structure answer: Definition, basic principle: transfer heat from hot fluid to cold fluid without mixing. Second law thermodynamics. Temperature gradient. Modes: conduction through wall, convection.

Types: Shell and tube, plate, finned tube, cross-flow, counter-flow, parallel flow, regenerative, recuperative, etc. Air preheater, radiator, etc.

Where used: HVAC, power plants, refrigeration, automotive,
```

**Lazy-KV, 12.5%, the sweep's "high fidelity" setting** (top-1 agreement 99.2%, NLL 0.288)

```text
 to=self<|message|>We need to explain how a heat exchanger works and where it is used.

Probably user wants explanation. Should be thorough, accessible? Possibly for student? Provide principles, types, applications.

We should structure answer: Definition, basic principle: transfer heat from hot fluid to cold fluid without mixing. Second law thermodynamics. Temperature gradient, conduction, convection.

Components: hot fluid, cold fluid, wall / surface.

Modes: parallel flow, counter flow, cross flow.

Types: Shell and tube, plate heat exchanger, finned tube, double pipe, air-cooled, regenerative, etc.

How it works step by step.
```

**Lazy-KV, 12.5%, strict pre-gate (outside the plan's grid)** (top-1 agreement 99.2%, NLL 0.288)

```text
 to=self<|message|>We need to explain how a heat exchanger works and where it is used.

Probably user wants explanation. Should be thorough, accessible? Possibly for student? Provide principles, types, applications.

We should structure answer: Definition, basic principle: transfer heat from hot fluid to cold fluid without mixing. Second law thermodynamics. Temperature gradient, conduction, convection.

Components: hot fluid, cold fluid, wall / surface.

Modes: parallel flow, counter flow, cross flow.

Types: Shell and tube, plate heat exchanger, finned tube, double pipe, air-cooled, regenerative, etc.

How it works step by step.
```

## Prompt 1: Write a Python function that returns the k most frequent words in a text, with a short docstring.

**Plain greedy** (top-1 agreement 100.0%, NLL 0.254)

```text
 to=self<|message|>We need to write a Python function that returns the k most frequent words in a text, with a short docstring.

Probably simple task. Need to consider requirements? The user prompt is simple. Probably they want code.

We should provide function. Possibly handle case-insensitivity, punctuation? Should be robust.

We need to decide signature: def top_k_frequent_words(text: str, k: int) -> list[str]: ??? Or list of tuples? "k most frequent words" ambiguous: return list of words, or list of (word, count) tuples? Typically return list of words. Could return list
```

**Lazy-KV, 12.5% of experts, the sweep's "max speed" setting** (top-1 agreement 98.4%, NLL 0.253)

```text
 to=self<|message|>We need to write Python function that returns k most frequent words in a text, with short docstring.

Probably simple task. Need to consider requirements? Probably user wants code.

We should provide function. Possibly handle case-insensitivity, punctuation, etc.

We should produce final answer with code block.

Probably define:

from collections import Counter
import re

def top_k_frequent_words(text: str, k: int) -> list[tuple[str, int]]:
    """Return the k most frequent words in text, case-insensitive."""
    ...

Should handle k <=0 return [].

Tokenization: re.findall(r
```

**Lazy-KV, 12.5%, the sweep's "high fidelity" setting** (top-1 agreement 97.7%, NLL 0.273)

```text
 to=self<|message|>We need to write Python function that returns k most frequent words in a text, with short docstring.

Probably simple task. Need to consider requirements? Probably user wants code.

We should provide function. Possibly handle case-insensitivity, punctuation, etc.

We should produce final answer with code block.

Probably define:

from collections import Counter
import re

def top_k_words(text, k):
    """Return the k most frequent words in text."""
    ...

Should handle k <=0 return [].

Tokenization: re.findall(r'\b\w+\b', text.lower())

Then Counter.most_common(k)

Return list
```

**Lazy-KV, 12.5%, strict pre-gate (outside the plan's grid)** (top-1 agreement 95.3%, NLL 0.390)

```text
 to=self<|message|>We need to write Python function that returns k most frequent words in a text, with short docstring.

Probably simple task. Need to consider requirements? Probably user wants code.

We should provide function. Possibly handle case-insensitivity, punctuation? Should be robust.

Probably define:

from collections import Counter
import re

def top_k_words(text, k):
    """Return the k most frequent words in text."""
    ...

Return list of tuples? Or list of words? Ambiguous. Typically k most frequent words returns list of (word, frequency). Or list of words. Need decide.

Common LeetCode problem: return
```

## Prompt 2: What were the main consequences of the invention of the steam engine?

**Plain greedy** (top-1 agreement 100.0%, NLL 0.302)

```text
 to=self<|message|>We need to answer: What were the main consequences of the invention of the steam engine?

We need to provide answer. Probably historical overview. Main consequences: Industrial Revolution, transportation, manufacturing, mining, agriculture, urbanization, economic growth, social changes, colonialism, military, energy transition, pollution, etc.

User asks simple question. Probably need to give thorough answer. Possibly structure: invention context: Newcomen 1712, Watt 1769, etc. Then consequences: 1. Industrial Revolution, mechanization of factories. 2. Transport revolution: steam locomotives, steamships. 
```

**Lazy-KV, 12.5% of experts, the sweep's "max speed" setting** (top-1 agreement 95.3%, NLL 0.554)

```text
 to=self<|message|>We need to answer: What were the main consequences of the invention of the steam engine?

We need to provide answer. Probably historical overview. Main consequences: Industrial Revolution, transportation, manufacturing, mining, agriculture, urbanization, economic growth, social changes, etc.

User asks simple question. Probably need to give thorough answer. Possibly structure: invention context: Newcomen, Thomas, etc. Steam engine development.

Consequences: 1. Industrial Revolution - mechanization of factories, textiles, iron, coal. 2. Transport revolution - steam locomotives, steamships, canals, railways. 3
```

**Lazy-KV, 12.5%, the sweep's "high fidelity" setting** (top-1 agreement 99.2%, NLL 0.312)

```text
 to=self<|message|>We need to answer: What were the main consequences of the invention of the steam engine?

We need to provide answer. Probably historical overview. Main consequences: Industrial Revolution, transportation, manufacturing, mining, agriculture, urbanization, economic growth, social changes, colonialism, military, energy transition, pollution, etc.

User asks simple question. Probably need to give thorough answer. Possibly structure: invention context: Newcomen 1712, Watt 1769, etc. Then consequences: 1. Industrial Revolution, 2. Factory system, 3. Transport revolution: steam locomotive, steamship, 
```

**Lazy-KV, 12.5%, strict pre-gate (outside the plan's grid)** (top-1 agreement 99.2%, NLL 0.295)

```text
 to=self<|message|>We need to answer: What were the main consequences of the invention of the steam engine?

We need to provide answer. Probably historical overview. Main consequences: Industrial Revolution, transportation, manufacturing, mining, agriculture, urbanization, economic growth, social changes, etc.

User asks simple question. Probably need to give thorough answer. Possibly structure: invention context: Newcomen 1712, Watt 1769. Consequences: 1. Industrial Revolution, mechanization of factories. 2. Transport revolution: steam locomotives, steamships. 3. Mining and energy. 4. Urbanization.
```
