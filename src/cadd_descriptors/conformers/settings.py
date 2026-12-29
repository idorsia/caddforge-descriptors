from dataclasses import dataclass


@dataclass
class ConformerSettings:
    num_confs: int = 500  # Initial number of conformers to generate
    rmsd_cluster_thresh: float = 0.5  # RMSD threshold for clustering
    max_mmff_iters: int = 200  # MMFF optimization steps per conformer
    top_n: int = 50  # Number of top conformers to keep
    temperature: float = 298.15  # K, for Boltzmann weights
