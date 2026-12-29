"""Plugin entry point wiring descriptor submodules."""

from __future__ import annotations

from importlib.util import find_spec

from caddforge.core import (
    ArtifactKind,
    InputPort,
    OutputPort,
    SplitContract,
    ToolPlugin,
)

from .aimnet2_psa.workflow import Aimnet2PsaConfig, Aimnet2PsaWorkflow
from .aimnet2_conformers.workflow import Aimnet2ConformersConfig, Aimnet2ConformersWorkflow
from .aimnet2_single_point.workflow import Aimnet2SinglePointConfig, Aimnet2SinglePointWorkflow
from .ani_conformers.workflow import AniConformersConfig, AniConformersWorkflow
from .ani_psa.workflow import AniPsaConfig, AniPsaWorkflow
from .cluster_molecules.workflow import ClusterMoleculesConfig, ClusterMoleculesWorkflow
from caddforge.core.artifacts import InputCompressionPolicy

from .dimorphite import distribution as dimorphite_distribution
from .dimorphite.workflow import DimorphiteConfig, DimorphiteWorkflow
from .phesa.workflow import PhesaConfig, PhesaWorkflow
from .phesa.distribution import prepare as prepare_phesa_chunks, collect as collect_phesa_chunks, verify as verify_phesa_chunks


class AniPsaTool(ToolPlugin):
    """Plugin entry class for the ANI-weighted PSA descriptor workflow."""

    section = "descriptors"
    name = "ani-psa"
    config_cls = AniPsaConfig
    workflow_cls = AniPsaWorkflow
    input_ports = (
        InputPort("smiles_file", ArtifactKind.FILE, "smiles_file", required=False),
    )
    output_ports = (
        OutputPort("results_json", ArtifactKind.FILE, "results_json"),
        OutputPort("results_csv", ArtifactKind.TABULAR_SCORES, "results_csv"),
    )


class AniConformersTool(ToolPlugin):
    """Plugin entry class for ANI re-ranked conformer generation."""

    section = "descriptors"
    name = "ani-conformers"
    config_cls = AniConformersConfig
    workflow_cls = AniConformersWorkflow
    input_ports = (
        InputPort("smiles_file", ArtifactKind.FILE, "smiles_file", required=False),
        InputPort(
            "structure_file",
            ArtifactKind.MOLECULE_COLLECTION,
            "structure_file",
            required=False,
        ),
    )
    output_ports = (
        OutputPort("results_json", ArtifactKind.FILE, "results_json"),
        OutputPort("ranked_conformers_sdf", ArtifactKind.MOLECULE_COLLECTION, "ranked_conformers_sdf"),
        OutputPort("ranked_conformers_csv", ArtifactKind.TABULAR_SCORES, "ranked_conformers_csv"),
    )


class Aimnet2PsaTool(ToolPlugin):
    """AIMNet2-2025 Boltzmann-weighted 3D PSA."""

    section = "descriptors"
    name = "aimnet2-psa"
    config_cls = Aimnet2PsaConfig
    workflow_cls = Aimnet2PsaWorkflow
    input_ports = AniPsaTool.input_ports
    output_ports = AniPsaTool.output_ports


class Aimnet2ConformersTool(ToolPlugin):
    """Regenerate conformers and rank with AIMNet2-2025."""

    section = "descriptors"
    name = "aimnet2-conformers"
    config_cls = Aimnet2ConformersConfig
    workflow_cls = Aimnet2ConformersWorkflow
    input_ports = AniConformersTool.input_ports
    output_ports = AniConformersTool.output_ports


class Aimnet2SinglePointTool(ToolPlugin):
    """Predict energies and partial charges for supplied 3D SDF geometries."""

    section = "descriptors"
    name = "aimnet2-single-point"
    config_cls = Aimnet2SinglePointConfig
    workflow_cls = Aimnet2SinglePointWorkflow
    input_ports = (InputPort("structure_file", ArtifactKind.MOLECULE_COLLECTION, "structure_file"),)
    output_ports = (
        OutputPort("results_json", ArtifactKind.FILE, "results_json"),
        OutputPort("energies_csv", ArtifactKind.TABULAR_SCORES, "energies_csv"),
        OutputPort("atomic_charges_csv", ArtifactKind.TABULAR_SCORES, "atomic_charges_csv"),
    )


class ClusterMoleculesTool(ToolPlugin):
    """Plugin entry class for molecule clustering."""

    section = "descriptors"
    name = "cluster-molecules"
    config_cls = ClusterMoleculesConfig
    workflow_cls = ClusterMoleculesWorkflow
    input_ports = (InputPort("molecules", ArtifactKind.MOLECULE_COLLECTION, "input_path"),)
    output_ports = (
        OutputPort("assignments_csv", ArtifactKind.TABULAR_SCORES, "assignments_csv"),
        OutputPort("centroids_csv", ArtifactKind.TABULAR_SCORES, "centroids_csv"),
        OutputPort("summary_json", ArtifactKind.FILE, "summary_json"),
        OutputPort("log", ArtifactKind.FILE, "log"),
        OutputPort("planning_json", ArtifactKind.FILE, "planning_json", required=False),
    )


class PhesaTool(ToolPlugin):
    """Plugin entry class for PheSA similarity scoring."""

    section = "descriptors"
    name = "phesa"
    config_cls = PhesaConfig
    workflow_cls = PhesaWorkflow
    split_contracts = tuple(SplitContract(input_field=field, prepare=prepare_phesa_chunks, collect=collect_phesa_chunks,
                            verify=verify_phesa_chunks, retains_inputs=True, legacy_scatter=False)
                            for field in ("candidate_smiles", "candidate_smiles_file", "candidate_sdf_files"))
    input_ports = (
        InputPort("reference_sdf", ArtifactKind.FILE, "reference_sdf", required=False),
        InputPort("reference_phesa_file", ArtifactKind.FILE, "reference_phesa_file", required=False),
        InputPort("candidates", ArtifactKind.MOLECULE_COLLECTION, "candidate_sdf_files", required=False),
        InputPort("candidate_smiles_file", ArtifactKind.FILE, "candidate_smiles_file", required=False),
        InputPort("candidate_records_manifest", ArtifactKind.FILE, "candidate_records_manifest", required=False),
    )
    output_ports = (
        OutputPort("scores", ArtifactKind.TABULAR_SCORES, "scores_csv"),
        OutputPort("alignments", ArtifactKind.TABULAR_SCORES, "alignment_manifest_csv"),
        OutputPort("aligned_reference", ArtifactKind.FILE, "aligned_reference_sdf"),
        OutputPort("aligned_candidates_dir", ArtifactKind.DIRECTORY, "aligned_candidates_dir", required=False),
        OutputPort(
            "aligned_candidates",
            ArtifactKind.MOLECULE_COLLECTION,
            "aligned_manifest_csv",
            path_collection_column="aligned_candidate_sdf",
        ),
        OutputPort(
            "merged_aligned_candidates",
            ArtifactKind.MOLECULE_COLLECTION,
            "merged_aligned_candidates_sdf",
            required=False,
        ),
    )

    if find_spec("caddforge.host") is not None:
        from .phesa import host as _host

        host_spec = _host.SPEC
        host_input_ports = _host.inputs(input_ports)
        output_ports = _host.outputs(output_ports)
        inspect_host_input = staticmethod(_host.inspect_input)


class DimorphiteTool(ToolPlugin):
    """Plugin entry class for Dimorphite-DL protonation-state enumeration."""

    section = "descriptors"
    name = "dimorphite"
    config_cls = DimorphiteConfig
    workflow_cls = DimorphiteWorkflow
    input_ports = (
        InputPort("records_manifest", ArtifactKind.FILE, "records_manifest", required=False),
        InputPort("smiles_file", ArtifactKind.FILE, "smiles_file", required=False,
                  compression=InputCompressionPolicy.NATIVE),
        InputPort(
            "structure_file",
            ArtifactKind.MOLECULE_COLLECTION,
            "structure_file",
            required=False,
            compression=InputCompressionPolicy.NATIVE,
        ),
    )
    output_ports = (
        OutputPort(
            "protonated_smiles",
            ArtifactKind.MOLECULE_COLLECTION,
            "protonated_smi",
            description="Tab-delimited SMILES file with one line per predicted state.",
        ),
        OutputPort(
            "protonation_table",
            ArtifactKind.TABULAR_SCORES,
            "protonation_csv",
            description="One row per predicted state, joined to its input molecule.",
        ),
        OutputPort(
            "summary",
            ArtifactKind.FILE,
            "summary_json",
            description="Engine version, settings and run counters.",
        ),
    )
    split_contracts = tuple(
        SplitContract(
            input_field=field, prepare=dimorphite_distribution.prepare,
            collect=dimorphite_distribution.collect, verify=dimorphite_distribution.verify,
            retains_inputs=True, legacy_scatter=False,
        )
        for field in ("smiles_file", "structure_file")
    )


if find_spec("caddforge.host") is not None:
    from .profiles import configure

    configure(Aimnet2PsaTool, ("aimnet", "torch"))
    configure(Aimnet2ConformersTool, ("aimnet", "torch"))
    configure(Aimnet2SinglePointTool, ("aimnet", "torch"))
    configure(AniPsaTool, ("torchani", "torch"))
    configure(AniConformersTool, ("torchani", "torch"))
    configure(ClusterMoleculesTool, ("scikit-learn", "pandas"))
    configure(DimorphiteTool, ("dimorphite-dl",))
