import importlib.metadata

try:
    __version__ = importlib.metadata.version("smallllm")
except importlib.metadata.PackageNotFoundError:
    pass
