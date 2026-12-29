"""Workbench declarations for local descriptor calculations."""

from caddforge.gui import (
    GuiFieldGroup,
    GuiInputChoiceSpec,
    GuiResultColumn,
    GuiResultView,
    GuiToolSpec,
)

from .tool import (
    Aimnet2ConformersTool,
    Aimnet2PsaTool,
    Aimnet2SinglePointTool,
    AniConformersTool,
    AniPsaTool,
    ClusterMoleculesTool,
    DimorphiteTool,
)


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
    if tool in (AniPsaTool, Aimnet2PsaTool):
        columns = (
            GuiResultColumn("source_record", "Source record", "number"),
            GuiResultColumn("smiles", "SMILES"),
            GuiResultColumn("name", "Name"),
            GuiResultColumn("boltzmann_avg_psa", "Weighted PSA", "number", "Å²"),
            GuiResultColumn("num_clusters", "Clusters", "number"),
            GuiResultColumn("num_representatives", "Representatives", "number"),
            GuiResultColumn("top_conf_ids", "Conformer IDs"),
            (GuiResultColumn("top_ani_energies_hartree", "ANI energies", unit="Hartree")
             if tool is AniPsaTool else
             GuiResultColumn("top_aimnet2_energies_hartree", "AIMNet2 energies", unit="Hartree")),
            GuiResultColumn("top_psa", "Conformer PSA", unit="Å²"),
        )
        if tool is Aimnet2PsaTool:
            columns += (GuiResultColumn("formal_charge", "Net charge", "number", "e"),
                        GuiResultColumn("boltzmann_weights", "Boltzmann weights"),
                        GuiResultColumn("optimize_geometry", "AIMNet2 optimization"),
                        GuiResultColumn("water_count", "Temporary waters", "number"),
                        GuiResultColumn("num_rejected", "Rejected conformers", "number"))
        columns += (GuiResultColumn("surface_method", "Surface definition"),)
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
AIMNET2 = (*ANI, "optimize_geometry", "water_shell")


TOOLS = (
    descriptor(
        Aimnet2PsaTool, "AIMNet2 polar surface area",
        "Optimize and weight ligand polar surface areas with AIMNet2-2025 and van der Waals radii.",
        (*AIMNET2, "temperature"), "results_csv", "Surface areas",
    ),
    descriptor(
        Aimnet2ConformersTool, "AIMNet2 conformers",
        "Regenerate, optimize and rank ligand conformers using AIMNet2-2025.",
        AIMNET2, "ranked_conformers_csv", "Ranked conformers",
    ),
    GuiToolSpec(
        tool_id="descriptors/aimnet2-single-point", title="AIMNet2 single point",
        category="Molecular descriptors", backends=("local",),
        description="Score existing 3D SDF structures with explicit hydrogens. Atom order and coordinates are preserved.",
        groups=(GuiFieldGroup("3D structures", ("structure_file",), step="inputs"),
                GuiFieldGroup("Method settings", ("device",))),
        fixed_fields={"model_name": Aimnet2SinglePointTool.config_cls.model_fields["model_name"].default},
        results=(GuiResultView("metrics"), GuiResultView("table", "Energies", "energies_csv"),
                 GuiResultView("table", "Atomic charges", "atomic_charges_csv")),
    ),
    descriptor(
        AniPsaTool,
        "ANI polar surface area",
        "Estimate ANI2x-weighted polar solvent-accessible area with van der Waals radii.",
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
