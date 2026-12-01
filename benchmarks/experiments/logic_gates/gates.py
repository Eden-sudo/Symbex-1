"""
gates.py -- binary convolutions whose count reads the bits through another logic gate (training only, PC).

GateConv replaces the count of XNOR(a, w) of a BinaryConv by the count of gate(a, w), gate per output channel
(AND, OR, XOR, XNOR, NAND, NOR; a mix gives channel j the gate number j mod k). Inputs and weights stay 1 bit.
The counts come from AND = conv(a, w), pop(a), pop(w) and the window's valid size nv (padding is no bit):
    xor = pop(a) + pop(w) - 2 AND, xnor = nv - xor, or = pop(a) + pop(w) - AND, nand = nv - AND, nor = nv - or
and the layer outputs the centered count 2 count - nv, so the XNOR gate gives exactly BinaryConv's +-1 sum.

    apply_gates(net, ("xnor", "and"))   the blocks' 3x3 convs of a BoolResNet8 become GateConvs (stem, 1x1 shortcut
                                        convs and the classifier stay XNOR)
"""
import torch
import torch.nn.functional as F

GATES = ("xnor", "xor", "and", "nand", "or", "nor")
# every count = c_nv nv + c_pa pop(a) + c_pw pop(w) + c_and AND: the coefficients per gate (GATES order)
COEFFS = ((1, -1, -1, 2), (0, 1, 1, -2), (0, 0, 0, 1), (1, 0, 0, -1), (0, 1, 1, -1), (1, -1, -1, 1))


def _sign():
    import model as resnet8                    # cnn_cifar_resnet8's model.py: its global sign() (the study swaps it)
    return resnet8.sign


def gate_onehot(n_out, gates, device=None):
    idx = torch.tensor([GATES.index(gates[j % len(gates)]) for j in range(n_out)], device=device)
    return F.one_hot(idx, len(GATES)).float().view(1, n_out, len(GATES), 1, 1)


def gate_counts(a, b, ones_in, stride, padding):
    """a, b in {0, 1} (input, weights); ones_in the valid-input mask. Counts (N, C, 6, H, W) in GATES order"""
    k = b.shape[-1]
    dot = F.conv2d(a, b, None, stride, padding)
    pa = F.conv2d(a.sum(1, keepdim=True), torch.ones(1, 1, k, k, device=a.device), None, stride, padding)
    pw = F.conv2d(ones_in, b.sum(1, keepdim=True), None, stride, padding)
    nv = F.conv2d(ones_in, torch.ones(1, 1, k, k, device=a.device), None, stride, padding) * b.shape[1]
    xor = pa + pw - 2 * dot
    orr = pa + pw - dot
    return torch.stack([nv - xor, xor, dot, nv - dot, orr, nv - orr], dim=2), nv


class GateConv(torch.nn.Conv2d):
    """a BinaryConv (same weight) with a gate per output channel; see the module docstring. Training forward: the
    count as COEFFS's linear form of the four terms (same numbers as gate_counts, without the (N, C, 6, H, W) stack)"""
    gates = ("xnor",)

    def forward(self, x):
        sign = _sign()
        a = (x + 1) / 2                                         # +-1 maps -> {0, 1} bits
        b = (sign(self.weight) + 1) / 2
        k = b.shape[-1]
        box = torch.ones(1, 1, k, k, device=x.device)
        ones_in = torch.ones(1, 1, *x.shape[2:], device=x.device)
        dot = F.conv2d(a, b, None, self.stride, self.padding)
        pa = F.conv2d(a.sum(1, keepdim=True), box, None, self.stride, self.padding)
        pw = F.conv2d(ones_in, b.sum(1, keepdim=True), None, self.stride, self.padding)
        nv = F.conv2d(ones_in, box, None, self.stride, self.padding) * b.shape[1]
        c = torch.tensor([COEFFS[GATES.index(self.gates[j % len(self.gates)])] for j in range(self.out_channels)],
                         dtype=x.dtype, device=x.device).t().reshape(4, 1, -1, 1, 1)
        count = c[0] * nv + c[1] * pa + c[2] * pw + c[3] * dot
        return 2 * count - nv


def apply_gates(net, gates):
    for blk in net.blocks:
        blk.conv.__class__ = GateConv
        blk.conv.gates = tuple(gates)
    return net
