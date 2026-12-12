"""Dense networks (CDT export/dense.py, layers/dense): the time of every layer (no counters inside symbex_dense yet)."""
NAME = "MLP (symbex_dense)"
FINE = False


def matches(text):
    return "symbex_mlp_infer" in text and "layers/dense/" in text
