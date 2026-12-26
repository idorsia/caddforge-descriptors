"""Workbench declarations for local descriptor calculations."""

from caddforge.gui import (
    GuiFieldGroup,
    GuiInputChoiceSpec,
    GuiResultColumn,
    GuiResultView,
    GuiToolSpec,
)

from .tool import AniConformersTool, AniPsaTool, ClusterMoleculesTool, DimorphiteTool


def descriptor(
    tool: type,
    title: str,
    description: str,
    controls: tuple[str, ...],
    table: str,
    label: str,
) -> GuiToolSpec:
    """Use producer defaults and shared input, computation and result controls."""
    fields = tool.config_cls.model_fields
    fixed = {
        key: value.get_default(call_default_factory=True)
        for key, value in fields.items()
        if key.endswith("_filename")
        or key
        in ("output_sdf_name", "kmedoids_temp_dir", "records_manifest", "model_name")
    }
    groups = [GuiFieldGroup("Method settings", controls)]
    choices = ()
    if "input_path" in fields:
        groups.insert(
            0,
            GuiFieldGroup(
                "Molecules", ("input_path", "smiles_column", "id_column"), step="inputs"
            ),
        )
    else:
        options = [
            GuiFieldGroup("One SMILES", ("smiles",), step="inputs"),
            GuiFieldGroup("SMILES list", ("smiles_list",), step="inputs"),
            GuiFieldGroup(
                "SMILES file", ("smiles_file", "smiles_column"), step="inputs"
            ),
        ]
        if "structure_file" in fields:
            options.append(GuiFieldGroup("SDF", ("structure_file",), step="inputs"))
        choices = (GuiInputChoiceSpec("seeds", "Molecules", tuple(options)),)
    columns = ()
    if tool is AniPsaTool:
        columns = (
            GuiResultColumn("source_record", "Source record", "number"),
            GuiResultColumn("smiles", "SMILES"),
            GuiResultColumn("name", "Name"),
            GuiResultColumn("boltzmann_avg_psa", "Weighted PSA", "number", "Å²"),
            GuiResultColumn("num_clusters", "Clusters", "number"),
            GuiResultColumn("num_representatives", "Representatives", "number"),
            GuiResultColumn("top_conf_ids", "Conformer IDs"),
            GuiResultColumn("top_ani_energies_hartree", "ANI energies", unit="Hartree"),
            GuiResultColumn("top_psa", "Conformer PSA", unit="Å²"),
        )
    return GuiToolSpec(
        tool_id=f"descriptors/{tool.name}",
        title=title,
        description=description,
        category="Molecular descriptors",
        backends=("local",),
        groups=tuple(groups),
        fixed_fields=fixed,
        input_choices=choices,
        results=(
            GuiResultView("metrics"),
            GuiResultView("table", label, table, columns),
        ),
    )


ANI = ("num_confs", "top_n", "rmsd_cluster_thresh", "max_mmff_iters", "device")
TOOLS = (
    descriptor(
        AniPsaTool,
        "ANI polar surface area",
        "Estimate legacy ANI2x-weighted polar surface area. Unclassified ligand atoms can have zero radius in this method.",
        (*ANI, "temperature"),
        "results_csv",
        "Surface areas",
    ),
    descriptor(
        AniConformersTool,
        "ANI conformers",
        "Regenerate coordinates and rank conformers for each molecule by ANI2x energy.",
        ANI,
        "ranked_conformers_csv",
        "Ranked conformers",
    ),
    descriptor(
        ClusterMoleculesTool,
        "Cluster molecules",
        "Group structures by similarity and identify representatives.",
        ("algorithm", "fingerprint_radius", "fingerprint_bits"),
        "assignments_csv",
        "Cluster membership",
    ),
    descriptor(
        DimorphiteTool,
        "Dimorphite protonation states",
        "Enumerate SMILES states over a pH range. Products have no coordinates.",
        ("ph_min", "ph_max", "precision", "max_variants", "ignore_failed_inputs"),
        "protonation_csv",
        "Protonation states",
    ),
)
