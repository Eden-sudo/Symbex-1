"""2D convolutions, fully binary (CDT method "boolean", layers/conv/symbex_bool): steps + the library's counters."""
NAME = "2D convolution (symbex_bool)"
FINE = True          # layers/conv/symbex_bool.c: SYMBEX_PF_* counters (thermometer, windows, popcount, pool, ...)


def matches(text):
    return "symbex_bool_net_run" in text
