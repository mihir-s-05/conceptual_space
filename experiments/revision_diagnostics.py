"""Small analytical controls for the December revision study. No model weights needed."""

import math
from random import Random


def attention_mass(tokens_per_chunk=4):
    """Equal logits. Two historical chunks and one equally scored current token."""
    n = tokens_per_chunk
    # A zero query yields equal dot products regardless of key normalization or rotation.
    return {
        "parent": 1 / 3,
        "selective_expansion": n / (n + 2),
        "duplicate_mean_instead_of_exact": n / (n + 2),
        "remove_slot_advantage": (n * math.exp(-math.log(n))) / (2 + n * math.exp(-math.log(n))),
        "fully_exact": n / (2 * n + 1),
    }


def memory_coordinates(steps=6, seed=0):
    """Compare the carried state for identical supplied updates, not entire networks."""
    rng = Random(seed)
    contextual = local = x = rng.uniform(-1, 1)
    memory = 0.0
    errors = []
    for _ in range(steps):
        attn, ffn = rng.uniform(-1, 1), rng.uniform(-1, 1)
        contextual += 1.5 * attn + 0.5 * ffn
        local += 0.5 * attn + 1.5 * ffn
        x += attn + ffn
        memory += attn - ffn
        errors.extend((abs(x - (contextual + local) / 2), abs(memory - (contextual - local))))
    return max(errors)


def timing_counts():
    """All reachable early/late assignments in the two routing schemes."""
    return {"independent": [(0, 0), (1, 0), (0, 1), (1, 1)], "complementary": [(1, 0), (0, 1)]}


if __name__ == "__main__":
    mass = attention_mass()
    assert math.isclose(mass["parent"], mass["remove_slot_advantage"])
    assert math.isclose(mass["selective_expansion"], 2 * mass["parent"])
    assert math.isclose(mass["selective_expansion"], mass["duplicate_mean_instead_of_exact"])
    assert memory_coordinates() < 1e-12
    assert {sum(pair) for pair in timing_counts()["complementary"]} == {1}
    print(mass)
    print("Maximum error in the state coordinate transform", memory_coordinates())
    print(timing_counts())
