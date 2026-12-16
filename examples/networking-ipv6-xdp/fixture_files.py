# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Keep failed writes from leaving a valid-looking prefix of a fixture."""

from contextlib import ExitStack, contextmanager


@contextmanager
def new_files(*paths):
    # Register cleanup only after exclusive creation. Keep it armed until
    # all streams, including buffered writers, have closed successfully.
    with ExitStack() as cleanup:
        with ExitStack() as opened:
            files = []
            for path in paths:
                stream = opened.enter_context(path.open("xb"))
                cleanup.callback(path.unlink, missing_ok=True)
                files.append(stream)
            yield files
        cleanup.pop_all()
