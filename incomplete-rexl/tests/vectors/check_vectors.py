#!/usr/bin/env python3
"""Recompute every line of the reference vectors in this directory.

Usage: python3 check_vectors.py [DIR]

DIR defaults to the directory of this script. Nothing here goes through the Rust code: the
scalar lines are recomputed with Python integers modulo p = 2^64 - 2^32 + 1, and the ring
lines from the definition of R_p = Z_p[X]/(X^{2n} - X^n + 1), in the coefficient domain.
Exit status: 0 if every line matches, 1 if one does not, 2 on a malformed file.

Lines are `op x ...` in hexadecimal, `#` starts a comment:
  goldilocks_scalar.txt
    add a b r, sub a b r, mul a b r    r = a op b mod p, for any 64-bit a, b
    reduce64 x r, reduce128 x r        r = x mod p
    inv a r                            r = a^-1 mod p
    pow a e r                          r = a^e mod p
  trinomial_k5.txt, trinomial_k6.txt   elements are their 2n coefficients
    mul a b c                          c = a b
    conj a c                           c = a(X^-1)
    trace a t                          t = Tr(a) / 2n, Tr the trace of multiplication by a
    tau t                              t = X^h + X^-h, 3h = 2n: t^3 - 3t + 1 = 0
    eval eta a r                       r = a mod (X^3 - eta), eta a root of Y^{2n/3} - Y^{n/3} + 1
"""

import collections
import pathlib
import sys

P = 2**64 - 2**32 + 1


def lines(path):
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#")[0].strip()
        if line:
            op, *fields = line.split()
            yield number, op, [int(x, 16) for x in fields]


def scalar(op, v):
    """Whether the last field of a scalar line is the result of `op` on the others."""
    *x, expected = v
    if op == "add":
        got = (x[0] + x[1]) % P
    elif op == "sub":
        got = (x[0] - x[1]) % P
    elif op == "mul":
        got = x[0] * x[1] % P
    elif op in ("reduce64", "reduce128"):
        got = x[0] % P
    elif op == "inv":
        got = pow(x[0], P - 2, P)
        if x[0] * got % P != 1:
            return False
    elif op == "pow":
        got = pow(x[0], x[1], P)
    else:
        raise ValueError(f"unknown op {op}")
    return got == expected


class Ring:
    """R_p of degree `d = 2n`, by schoolbook arithmetic on coefficient lists."""

    def __init__(self, d):
        self.d, self.n = d, d // 2
        # X^-1 = X^{n-1} - X^{2n-1}, as X^n - X^{2n} = 1.
        x_inv = [0] * d
        x_inv[self.n - 1], x_inv[d - 1] = 1, P - 1
        self.inverse_powers = [[1] + [0] * (d - 1)]
        for _ in range(1, d):
            self.inverse_powers.append(self.mul(self.inverse_powers[-1], x_inv))
        # Tr(X^i), the trace of the matrix of multiplication by X^i in the basis 1, X, ...:
        # the sum over j of the coefficient of X^j in X^{i+j}.
        powers = [[1] + [0] * (d - 1)]
        for _ in range(1, 2 * d):
            top = powers[-1][-1]
            shifted = [0] + powers[-1][:-1]
            shifted[self.n] = (shifted[self.n] + top) % P
            shifted[0] = (shifted[0] - top) % P
            powers.append(shifted)
        self.monomial_traces = [sum(powers[i + j][j] for j in range(d)) % P for i in range(d)]

    def mul(self, a, b):
        d, n = self.d, self.n
        c = [0] * (2 * d - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    c[i + j] += x * y
        # X^{2n} = X^n - 1, from the top down.
        for i in range(2 * d - 2, d - 1, -1):
            c[i - n] += c[i]
            c[i - d] -= c[i]
        return [x % P for x in c[:d]]

    def conj(self, a):
        out = [0] * self.d
        for x, power in zip(a, self.inverse_powers):
            if x:
                out = [(o + x * y) % P for o, y in zip(out, power)]
        return out

    def trace_over_degree(self, a):
        trace = sum(x * t for x, t in zip(a, self.monomial_traces))
        return trace * pow(self.d, P - 2, P) % P

    def check(self, op, v):
        d = self.d
        if op == "mul":
            return self.mul(v[:d], v[d : 2 * d]) == v[2 * d :]
        if op == "conj":
            return self.conj(v[:d]) == v[d:]
        if op == "trace":
            return [self.trace_over_degree(v[:d])] == v[d:]
        if op == "tau":
            h = d // 3
            x_h = [0] * d
            x_h[h] = 1
            tau = [(x + y) % P for x, y in zip(x_h, self.conj(x_h))]
            cube = self.mul(self.mul(v, v), v)
            minimal = [(x - 3 * y) % P for x, y in zip(cube, v)]
            minimal[0] = (minimal[0] + 1) % P
            return v == tau and not any(minimal)
        if op == "eval":
            eta, a, r = v[0], v[1 : 1 + d], v[1 + d :]
            slots = d // 3
            root = (pow(eta, slots, P) - pow(eta, slots // 2, P) + 1) % P == 0
            # Part t of a, the coefficients of X^{3s + t}, evaluated at X^3 = eta.
            residue = [
                sum(a[3 * s + t] * pow(eta, s, P) for s in range(slots)) % P for t in range(3)
            ]
            return root and residue == r
        raise ValueError(f"unknown op {op}")


def main():
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help")):
        print(__doc__.strip())
        return 0 if len(sys.argv) == 2 else 2
    directory = pathlib.Path(sys.argv[1]) if len(sys.argv) == 2 else pathlib.Path(__file__).parent
    sets = [
        ("goldilocks_scalar.txt", scalar),
        ("trinomial_k5.txt", Ring(96).check),
        ("trinomial_k6.txt", Ring(192).check),
    ]
    mismatches = 0
    for name, check in sets:
        counts = collections.Counter()
        bad = []
        for number, op, v in lines(directory / name):
            counts[op] += 1
            if not check(op, v):
                bad.append(f"{name}:{number} ({op})")
        total = sum(counts.values())
        summary = ", ".join(f"{n} {op}" for op, n in sorted(counts.items()))
        print(f"{name}: {total} lines ({summary}), {len(bad)} mismatches")
        for line in bad:
            print(f"  mismatch at {line}")
        mismatches += len(bad)
    return 1 if mismatches else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, IndexError) as error:
        print(f"check_vectors.py: {error}", file=sys.stderr)
        sys.exit(2)
