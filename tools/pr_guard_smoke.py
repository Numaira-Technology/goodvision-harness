"""Temporary file to check that the PR guard reports a swallowed error. Do not merge."""


def drop(queue, item):
    try:
        queue.remove(item)
    except ValueError:
        pass
