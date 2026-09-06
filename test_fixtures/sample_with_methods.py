from . import utils
from ..core import helpers as h
import numpy as np

class Foo:
    def bar(self):
        def inner():
            pass
        return inner

    @staticmethod
    def baz():
        pass

    class Nested:
        def method(self):
            pass

async def top_level_async():
    pass
