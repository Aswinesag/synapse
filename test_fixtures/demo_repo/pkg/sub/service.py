from . import core          # level=1, "current package" (pkg.sub), imports core.py
from .core import run       # level=1, same package, named import
import requests             # external, third-party

def start():
    return core.run()
