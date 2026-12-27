# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-threaded CPython batches. The launcher records sys.audit markers."""

import sys


def py_cli_startup_imports():
    import ast
    import collections
    import json
    import pathlib
    import re

    sys.audit("trace.phase")
    names = re.findall(r"\w+", "trace startup trace")
    tree = ast.parse(" + ".join(names))
    print(json.dumps([collections.Counter(names), pathlib.Path(".").name,
                      len(list(ast.walk(tree)))]))


def py_compiler_ast_pipeline():
    import ast

    modules = []
    for index in range(50):
        source = f"""
def square(value):
    return value * value + {index}

values = [square(n) for n in range(64)]
total = sum(values)
"""
        modules.append(ast.parse(source, filename=f"module_{index}.py"))

    sys.audit("trace.phase")

    class Increment(ast.NodeTransformer):
        def visit_Constant(self, node):
            return ast.copy_location(ast.Constant(node.value + 1), node)

    total = 0
    for index, tree in enumerate(modules):
        namespace = {}
        code = compile(Increment().visit(tree), f"module_{index}.py", "exec")
        exec(code, namespace)
        total += namespace["total"]
    print(total)


def py_data_etl_batch():
    import csv
    import heapq
    import io
    import json
    import re

    data = io.StringIO()
    writer = csv.writer(data)
    for index in range(2000):
        writer.writerow([f" Area-{index % 127} ", json.dumps({"n": index % 97})])
    data.seek(0)
    rows = [(name, json.loads(value)["n"]) for name, value in csv.reader(data)]

    sys.audit("trace.phase")
    totals = {}
    for name, value in rows:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        totals[key] = totals.get(key, 0) + value
    print(json.dumps(heapq.nlargest(8, totals.items(), key=lambda pair: pair[1])))


if __name__ == "__main__":
    sys.audit("trace.phase")
    batches = (py_cli_startup_imports, py_compiler_ast_pipeline, py_data_etl_batch)
    {batch.__name__: batch for batch in batches}[sys.argv[1]]()
    sys.audit("trace.phase")
    import gc
    gc.collect()
