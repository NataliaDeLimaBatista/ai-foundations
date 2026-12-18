[English](exercise.md) | [🇧🇷 Português (Brasil)](exercise.pt-BR.md)

# Can a token see the future?

At *bolsa* in “A bolsa caiu”, how much does *caiu* change the output? Treat words as tokens and values as scalars. These illustrative scores stand in for scaled query–key dot products.

|Token|Score|Exponential|Value|
|---|---:|---:|---:|
|A|0|1|2|
|bolsa|ln(2)|2|8|
|caiu|0|1|26|

Normalize the exponentials to sum to one (softmax). Multiply each value by its weight and add. Repeat with a causal mask that excludes the future token. What if 26 becomes −30?

<details>
<summary>Check your arithmetic</summary>

Full attention gives (2 + 16 + 26)/4 = 11, then −3. Causal attention gives (2 + 16)/3 = 6 both times. Mask before normalization. Simply dropping the last term would give 4.5 because the remaining weights sum to 0.75.

</details>

Run `python3 examples/attention.py` at the root. Expect pairs (11, 6) and (−3, 6). Try setting the middle score to zero. In a vector each dimension uses the same weights within a head. Compare section 3.2.1 of [Attention Is All You Need](books-and-papers.md#transformers) with the [visual explanation](videos.md).

[Back](README.md)
