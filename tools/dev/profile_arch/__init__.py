"""
profile_arch -- what fine_profile.py needs to know about each kind of network, one module per architecture.

Every exported header (MLP, 1D and 2D convolutions) has the same step interface: SYMBEX_MARK(k) before the first
step and after each one, SYMBEX_MLP_N_STEPS and the step names (symbex_mlp_steps). So the time of every step is
measured the same way for all of them, in fine_profile.py. What changes per architecture, and lives here:
    NAME       the architecture, as printed
    matches()  whether an exported header is of this architecture
    FINE       True when lib_symbex has cycle counters inside the functions of its layers (-DSYMBEX_FINE_PROFILE):
               fine_profile.py then prints them (FUNCTIONS); False: the steps only
"""
from . import conv1d, conv2d, mlp

ARCHS = (conv2d, conv1d, mlp)          # most specific first: the convolution headers also define symbex_mlp_infer


def detect(header_text):
    """The architecture module of an exported header, or None."""
    for arch in ARCHS:
        if arch.matches(header_text):
            return arch
    return None
