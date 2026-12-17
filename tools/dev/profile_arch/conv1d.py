"""1D convolutions (layers/conv/symbex_bool1d): the time of every step (no counters inside symbex_bool1d yet)."""
NAME = "1D convolution (symbex_bool1d)"
FINE = False


def matches(text):
    return "symbex_bool1d" in text
