"""Declarative descriptor workbench integration; no native engine imports."""
from .setup_views import TOOLS
from typing import Any
from caddforge.core import Job, Result
from caddforge.gui import GuiFieldGroup, GuiInputChoiceSpec, GuiResultColumn, GuiResultView, GuiToolSpec


def analysis(job: Job, result: Result | None) -> dict[str, Any]:
    """Describe committed artifacts without scientific analysis."""
    paths = result.paths if result else {}
    paired = paths.get("alignment_manifest_csv")
    columns = tuple(GuiResultColumn(key, label, type="number", ascending=False) for key, label in (
        ("total_similarity", "Total similarity"), ("shape_similarity", "Shape similarity"),
        ("pharmacophore_similarity", "Pharmacophore similarity"), ("volume_contribution", "Volume contribution")))
    return {"kind": "alignments" if paired else "table", "table_path": paired or paths.get("scores_csv"),
            "columns": [{"key": "candidate_id", "label": "Candidate", "type": "string"},
                        *[vars(column) for column in columns],
                        {"key": "outcome", "label": "Outcome", "type": "string"},
                        {"key": "error", "label": "Error", "type": "string"}],
            "warnings": [] if paired else ["Legacy results have no recorded per-candidate reference; alignment overlays are unavailable."]}


class DescriptorsGuiExtension:
    """Expose descriptors through the shared host workbench."""
    plugin_id = "descriptors"
    display_name = "Molecular descriptors"
    api_version = "v1"
    ui_compat_version = "1"
    nav_items = []
    remote_modules = []
    router = None
    frontend_dir = None
    remote_entry = None
    tools = (GuiToolSpec(
        tool_id="descriptors/phesa", title="PheSA", category="Molecular descriptors",
        fixed_fields={"candidate_records_manifest": None},
        description="Compare molecular shape and pharmacophores with a reference and inspect aligned molecules.",
        groups=(GuiFieldGroup("Similarity", ("max_confs", "pp_weight")),
                GuiFieldGroup("Output options", ("scores_csv_name", "aligned_dir_name", "write_merged_aligned_candidates_sdf", "merged_aligned_candidates_sdf_name"), advanced=True)),
        input_choices=(
            GuiInputChoiceSpec("reference", "Reference", tuple(GuiFieldGroup(title, (field,), step="inputs") for title, field in (
                ("SMILES", "reference_smiles"), ("SDF", "reference_sdf"), ("Encoded PheSA", "reference_phesa_file")))),
            GuiInputChoiceSpec("candidates", "Candidates", (
                GuiFieldGroup("SMILES file", ("candidate_smiles_file", "candidate_smiles_column"), step="inputs"),
                GuiFieldGroup("Inline SMILES", ("candidate_smiles",), step="inputs"),
                GuiFieldGroup("SDF files", ("candidate_sdf_files",), step="inputs"))),
        ), results=(GuiResultView("metrics"), GuiResultView("alignments", path_key="alignment_manifest_csv")),
        analysis_adapter=analysis, terminal_diagnostics=True), *TOOLS)
