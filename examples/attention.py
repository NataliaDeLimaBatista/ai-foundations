"""Compare full and causal attention."""
from math import exp, log


def attention(scores, values):
    if not scores or len(scores) != len(values):
        raise ValueError("Expected one value per score and at least one score")
    peak = max(scores)
    weights = [exp(score - peak) for score in scores]
    return sum(w * v for w, v in zip(weights, values)) / sum(weights)


if __name__ == "__main__":
    scores = [0, log(2), 0]
    for last in (26, -30):
        values = [2, 8, last]
        print(attention(scores, values), attention(scores[:2], values[:2]))
