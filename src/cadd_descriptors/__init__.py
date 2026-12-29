"""CADDForge descriptors public API, loaded lazily for lightweight discovery."""
from importlib import import_module
from typing import Any

__all__ = ['AdmetAIConfig',
 'AdmetAIWorkflow',
 'AdmetPredictor',
 'AdmetAITool',
 'AniPsaConfig',
 'AniPsaWorkflow',
 'AniConformersConfig',
 'AniConformersWorkflow',
 'AniPsaTool',
 'AniConformersTool',
 'ClusterMoleculesTool',
 'PhesaTool',
 'DimorphiteConfig',
 'DimorphiteWorkflow',
 'MoleculeProtonation',
 'ProtonationSettings',
 'ProtonationVariant',
 'enumerate_protonation_states',
 'DimorphiteTool',
 'ClusterMoleculesConfig',
 'ClusterMoleculesWorkflow',
 'PhesaConfig',
 'PhesaWorkflow',
 'ConformerSettings',
 'ani_energies_for_conformers',
 'boltzmann_averaged_psa',
 'boltzmann_weights_from_energies',
 'cluster_conformers',
 'compute_3d_psa_for_conformer',
 'compute_3d_psa_for_conformers',
 'generate_conformers',
 'pipeline_boltzmann_3d_psa',
 'seed_everything',
 'select_top_n_by_ani']

_EXPORTS = {'AdmetAIConfig': ('admet_ai', 'AdmetAIConfig'),
 'AdmetAIWorkflow': ('admet_ai', 'AdmetAIWorkflow'),
 'AdmetPredictor': ('admet_ai', 'AdmetPredictor'),
 'AdmetAITool': ('tool', 'AdmetAITool'),
 'AniConformersConfig': ('ani_conformers', 'AniConformersConfig'),
 'AniConformersWorkflow': ('ani_conformers', 'AniConformersWorkflow'),
 'boltzmann_averaged_psa': ('ani_psa.pipeline', 'boltzmann_averaged_psa'),
 'boltzmann_weights_from_energies': ('ani_psa.pipeline',
                                     'boltzmann_weights_from_energies'),
 'compute_3d_psa_for_conformer': ('ani_psa.pipeline', 'compute_3d_psa_for_conformer'),
 'compute_3d_psa_for_conformers': ('ani_psa.pipeline', 'compute_3d_psa_for_conformers'),
 'pipeline_boltzmann_3d_psa': ('ani_psa.pipeline', 'pipeline_boltzmann_3d_psa'),
 'ConformerSettings': ('ani_utils', 'ConformerSettings'),
 'ani_energies_for_conformers': ('ani_utils', 'ani_energies_for_conformers'),
 'cluster_conformers': ('ani_utils', 'cluster_conformers'),
 'generate_conformers': ('ani_utils', 'generate_conformers'),
 'seed_everything': ('ani_utils', 'seed_everything'),
 'select_top_n_by_ani': ('ani_utils', 'select_top_n_by_ani'),
 'AniPsaConfig': ('ani_psa.workflow', 'AniPsaConfig'),
 'AniPsaWorkflow': ('ani_psa.workflow', 'AniPsaWorkflow'),
 'ClusterMoleculesConfig': ('cluster_molecules', 'ClusterMoleculesConfig'),
 'ClusterMoleculesWorkflow': ('cluster_molecules', 'ClusterMoleculesWorkflow'),
 'PhesaConfig': ('phesa', 'PhesaConfig'),
 'PhesaWorkflow': ('phesa', 'PhesaWorkflow'),
 'AniConformersTool': ('tool', 'AniConformersTool'),
 'AniPsaTool': ('tool', 'AniPsaTool'),
 'ClusterMoleculesTool': ('tool', 'ClusterMoleculesTool'),
 'PhesaTool': ('tool', 'PhesaTool'),
 'DimorphiteConfig': ('dimorphite', 'DimorphiteConfig'),
 'DimorphiteWorkflow': ('dimorphite', 'DimorphiteWorkflow'),
 'MoleculeProtonation': ('dimorphite', 'MoleculeProtonation'),
 'ProtonationSettings': ('dimorphite', 'ProtonationSettings'),
 'ProtonationVariant': ('dimorphite', 'ProtonationVariant'),
 'enumerate_protonation_states': ('dimorphite', 'enumerate_protonation_states'),
 'DimorphiteTool': ('tool', 'DimorphiteTool'),
}


def __getattr__(name: str) -> Any:
    """Retain public imports while deferring optional scientific dependencies."""
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(f".{module}", __name__), attribute)
    globals()[name] = value
    return value
