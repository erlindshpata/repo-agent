"""A tiny calculator module used as RepoAgent's test bed.

It contains one intentional bug (see ``multiply``) that makes the
accompanying test suite fail — the agent's job is to find and fix it.
"""


class Calculator:
    """Basic arithmetic operations."""

    def add(self, a, b):
        return a + b

    def subtract(self, a, b):
        return a - b

    def multiply(self, a, b):
        # BUG: this should return a * b, not a + b.
        return a * b

    def divide(self, a, b):
        if b == 0:
            raise ValueError("Cannot divide by zero")
        return a / b