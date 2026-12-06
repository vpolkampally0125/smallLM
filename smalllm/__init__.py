import importlib.metadata

try:
    __version__ = importlib.metadata.version("smalllm")
except importlib.metadata.PackageNotFoundError:
    pass
