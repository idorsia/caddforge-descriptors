"""The descriptor package exposes only its supported tool plugins."""

from cadd_descriptors import tool
from caddforge.core import ToolPlugin


def test_package_exposes_only_supported_descriptor_plugins() -> None:
    plugins = {
        cls.name for cls in vars(tool).values()
        if isinstance(cls, type) and ToolPlugin in cls.__mro__[1:]
    }
    assert plugins == {
        "admet-ai",
        "ani-psa",
        "ani-conformers",
        "cluster-molecules",
        "dimorphite",
        "phesa",
    }


def test_ani_templates() -> None:
    import yaml
    from typer.testing import CliRunner
    from caddforge.cli.main import app

    for plugin in (tool.AniConformersTool, tool.AniPsaTool):
        response = CliRunner().invoke(app, ["show-config", "descriptors", plugin.name])
        assert response.exit_code == 0, response.output
        data = yaml.safe_load(response.output)
        assert set(data) == set(plugin.config_cls.model_fields)
        assert plugin.config_cls.model_validate(data).smiles == "CCO"
