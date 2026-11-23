"""The descriptor package exposes only its supported tool plugins."""

from cadd_descriptors import tool
from caddforge.core import ToolPlugin


def test_package_exposes_only_supported_descriptor_plugins() -> None:
    plugins = {
        cls.name for cls in vars(tool).values()
        if isinstance(cls, type) and ToolPlugin in cls.__mro__[1:]
    }
    assert plugins == {
        "ani-psa",
        "ani-conformers",
        "cluster-molecules",
        "dimorphite",
        "phesa",
    }
