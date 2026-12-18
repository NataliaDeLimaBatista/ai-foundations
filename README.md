[English](README.md) | [🇧🇷 Português (Brasil)](README.pt-BR.md)

![Natália · BR → Shanghai](signal.svg)

# AI Foundations · Causal attention

**When a model learns to complete “A bolsa ___” (“The stock market ___”), how do we keep it from seeing the answer during training?**

I'm Natália, an AI master's student at Fudan University. In this first lesson we'll explore that question with three Portuguese words, pencil and paper. All you need is a weighted average.

**[Start the 10-minute challenge →](exercise.md)** · [Open in Colab](https://colab.research.google.com/github/NataliaDeLimaBatista/ai-foundations/blob/main/notebooks/attention.ipynb) · [Preview the notebook](notebooks/attention.ipynb)

## Which positions can each token use?

Training can process the whole sentence “A bolsa caiu” (“The stock market fell”) at once. A causal mask controls which positions participate in each calculation. Read one row at a time.

| Query position ↓ | A | bolsa | caiu |
|:---|:---:|:---:|:---:|
| A | ✓ | — | — |
| **bolsa** | ✓ | ✓ | — |
| caiu | ✓ | ✓ | ✓ |

In row two, the **query** at “bolsa” is compared with the **keys** at allowed positions. Softmax converts the scores into weights that sum to 1. These weights determine how the **values** are combined.

## Study path

1. **Calculate.** In the [worked exercise](exercise.md), compare the full sentence with row two.
2. **Experiment.** In the [bilingual notebook](notebooks/attention.ipynb), change the value of “caiu”. Predict which output will change before running the code.
3. **Explain.** Why does zeroing a weight after softmax without renormalizing give the wrong average?

To check locally, run `python3 examples/attention.py` from the repository root. The [script](examples/attention.py) uses only the Python 3 standard library. Each row prints full attention followed by causal attention. The numbers are illustrative and do not come from a trained model.

## Go deeper

Watch the second [attention video](videos.md), then find Q, K and V in section 3.2.1 of [Attention Is All You Need](books-and-papers.md#transformers). Section 3.2.3 explains how the decoder blocks future positions.

[Books and papers](books-and-papers.md) · [Videos](videos.md)

## Contribute

Where did you get stuck? [Open an issue](https://github.com/NataliaDeLimaBatista/ai-foundations/issues) with your calculation, leaving out personal information. For new activities, include both languages, the source and a test.
