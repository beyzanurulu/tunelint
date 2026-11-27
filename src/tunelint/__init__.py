"""tunelint: fine-tune verisi için kontrol aracı."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tunelint")
except PackageNotFoundError:  # kurulmadan kaynak koddan çalıştırılıyorsa
    __version__ = "0.0.0"
