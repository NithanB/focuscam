"""FocusCam MVP package."""

from importlib.resources import files


def get_config_path() -> str:
  """Return the default config file path bundled with the package."""
  return str(files(__name__) / "config.yaml")


__all__ = ["get_config_path"]
