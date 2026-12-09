"""Dataset handling: unified video records, frame caching, clip windows and splits."""

from .records import VideoRecord, load_index, save_index

__all__ = ["VideoRecord", "load_index", "save_index"]
