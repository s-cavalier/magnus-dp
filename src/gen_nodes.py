import argparse
import numpy as np
from numpy.polynomial.legendre import leggauss

def build_data(max_n: int):
    offsets = [0]
    all_nodes = []
    all_weights = []

    cursor = 0

    for n in range(1, max_n + 1):
        offsets.append(cursor)

        nodes, weights = leggauss(n)

        nodes = 0.5 * (nodes + 1.0)
        weights = 0.5 * weights

        all_nodes.extend(nodes)
        all_weights.extend(weights)

        cursor += n

    return offsets, all_nodes, all_weights


def build_file(max_n: int, out_path: str):
    offsets, nodes, weights = build_data(max_n)
    with open(out_path, "w") as f:
        f.write('#include "gausslegendre.hpp"\n\n')
        for name, values, value_type in (("offsets", offsets, "std::size_t"), ("nodes", nodes, "double"), ("weights", weights, "double")):
            f.write(f"static const {value_type} gl_{name}[] = {{\n")
            for i in range(0, len(values), 8):
                chunk = values[i:i + 8]
                f.write("        " + ", ".join(v.hex() if isinstance(v, float) else str(v) for v in chunk) + ",\n")
            f.write("};\n\n")
        f.write('extern "C" const Magnus::detail::GLNodeData _binary_gl_nodes_bin_start = {\n')
        f.write(f"    {max_n}, gl_offsets, gl_nodes, gl_weights\n")
        f.write("};\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("N", type=int)
    parser.add_argument("out_path", nargs="?", default="gl-nodes.cpp")

    args = parser.parse_args()

    if args.N < 1: raise ValueError("N must be >= 1")

    build_file(args.N, args.out_path)


if __name__ == "__main__":
    main()
