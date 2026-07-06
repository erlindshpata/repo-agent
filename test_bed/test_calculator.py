"""Unit tests for the calculator test bed.

``test_multiply`` currently FAILS because ``Calculator.multiply`` adds instead
of multiplying. The other two tests pass, so a correct fix must be surgical.
"""
import pytest

from calculator import Calculator


def test_add():
    calc = Calculator()
    assert calc.add(2, 3) == 5


def test_multiply():
    calc = Calculator()
    assert calc.multiply(3, 4) == 12  # fails today: 3 + 4 == 7


def test_divide_by_zero():
    calc = Calculator()
    with pytest.raises(ValueError):
        calc.divide(1, 0)
