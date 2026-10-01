"""Built-in hand-gesture packs.

The short imports below are kept as the public convenience API::

    from gestures.packs import asl, numbers, static
    selected = static.pack + numbers.pack + asl.pack

Each object is also available from its canonical module under
``gestures.packs.hand``.
"""

from gestures.packs.hand import numbers, static
from gestures.packs.hand.alphabets import asl
from gestures.packs.hand.mudras import basic as mudras

__all__ = ["static", "numbers", "asl", "mudras"]
