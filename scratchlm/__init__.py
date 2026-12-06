import importlib.metadata

try:
    __version__ = importlib.metadata.version("scratchlm")
except importlib.metadata.PackageNotFoundError:
    pass
