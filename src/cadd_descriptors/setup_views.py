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


def admet_analysis(job, result):
    from .admet_ai.predictor import IDENTITY, PROPERTIES
    columns = [dict(key=k, label=k.replace("_", " ").title(),
                    type="number" if k == "source_record" else "string") for k in IDENTITY]
    for key in result.extra["columns"] if result else ():
        prop = PROPERTIES[key]
        columns.append(dict(key=key, label=prop["name"], type="number",
                            unit=prop["units"] if prop["units"] != "-" else None))
    return dict(kind="table", columns=columns, metrics=result.metrics if result else {},
                table_path=result.paths.get("predictions_csv") if result else None)


TOOLS = (
    GuiToolSpec(
        tool_id="descriptors/admet-ai", title="ADMET-AI", category="Molecular descriptors",
        description="Predict 41 ADMET endpoints locally with ADMET-AI v2.0.1.",
        backends=("local",),
        input_choices=(GuiInputChoiceSpec("seeds", "Molecules", (
            GuiFieldGroup("One SMILES", ("smiles",), step="inputs"),
            GuiFieldGroup("SMILES list", ("smiles_list",), step="inputs"),
            GuiFieldGroup("SMILES file", ("smiles_file", "smiles_column", "id_column"), step="inputs"),
            GuiFieldGroup("SDF", ("structure_file",), step="inputs"),
        )),),
        groups=(GuiFieldGroup("Prediction", ("include_physchem", "batch_size", "device", "ignore_failed_inputs")),),
        fixed_fields={"predictions_filename": "predictions.csv", "summary_filename": "summary.json"},
        results=(GuiResultView("metrics"), GuiResultView("table", "Predictions", "predictions_csv")),
        analysis_adapter=admet_analysis,
    ),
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
