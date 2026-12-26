"""Cluster molecules based on SMILES using multiple algorithms."""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import Field, model_validator
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from caddforge.config import BaseConfig
from caddforge.core.execution import default_run_directory
from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

logger = logging.getLogger(__name__)


Algorithm = Literal["butina", "agglomerative", "dbscan", "hdbscan", "kmedoids", "scaffold", "affinity_propagation"]


class ClusterMoleculesConfig(BaseConfig):  # type: ignore[misc]
    """Configuration for molecule clustering."""

    input_path: Path
    smiles_column: str = Field(default="smiles", description="SMILES column when using CSV/TSV.")
    id_column: str | None = Field(default=None, description="Optional ID column to carry into outputs.")
    algorithm: Algorithm = Field(default="butina")
    fingerprint_radius: int = Field(default=2, ge=1, description="Morgan fingerprint radius.")
    fingerprint_bits: int = Field(default=2048, ge=64, description="Morgan fingerprint bit length.")
    butina_cutoff: float = Field(default=0.6, gt=0, lt=1, description="Tanimoto similarity cutoff for Butina (higher = stricter).")
    agglomerative_n_clusters: int | None = Field(
        default=None, description="Number of clusters for agglomerative (optional if using distance threshold)."
    )
    agglomerative_distance_threshold: float | None = Field(
        default=None, description="Optional distance threshold for agglomerative (if set, n_clusters must be None)."
    )
    dbscan_eps: float = Field(default=0.4, gt=0, description="DBSCAN eps (distance).")
    dbscan_min_samples: int = Field(default=3, ge=1, description="DBSCAN min_samples.")
    hdbscan_min_cluster_size: int = Field(default=5, ge=2, description="HDBSCAN min_cluster_size.")
    kmedoids_n_clusters: int = Field(default=5, ge=2, description="Number of clusters for k-medoids.")
    kmedoids_mode: Literal["auto", "exact_ram", "exact_disk", "approximate"] = Field(
        default="auto",
        description="Planning mode for k-medoids: choose automatically or force an execution strategy.",
    )
    kmedoids_memory_budget_gb: float | None = Field(
        default=None,
        gt=0,
        description="Optional RAM budget for k-medoids planning. Defaults to a fraction of available RAM.",
    )
    kmedoids_disk_budget_gb: float | None = Field(
        default=None,
        gt=0,
        description="Optional temp disk budget for k-medoids planning. Defaults to a fraction of free disk space.",
    )
    kmedoids_max_exact_n: int = Field(
        default=5000,
        ge=2,
        description="Maximum dataset size for in-memory exact k-medoids planning.",
    )
    kmedoids_max_exact_pairs: int = Field(
        default=25_000_000,
        ge=1,
        description="Maximum pair count for in-memory exact k-medoids planning.",
    )
    kmedoids_max_exact_disk_n: int = Field(
        default=20000,
        ge=2,
        description="Maximum dataset size for disk-backed exact k-medoids planning.",
    )
    kmedoids_max_exact_disk_pairs: int = Field(
        default=100_000_000,
        ge=1,
        description="Maximum pair count for disk-backed exact k-medoids planning.",
    )
    kmedoids_batch_size: int = Field(
        default=1024,
        ge=16,
        description="Batch size used for exact k-medoids assignments and cost evaluation.",
    )
    kmedoids_max_iter: int = Field(
        default=20,
        ge=1,
        description="Maximum number of swap iterations for the exact PAM fallback.",
    )
    kmedoids_minibatch_size: int = Field(
        default=4096,
        ge=32,
        description="Mini-batch size for the approximate sparse k-means fallback.",
    )
    kmedoids_local_refine_limit: int = Field(
        default=128,
        ge=2,
        description="Maximum cluster size for exact local medoid refinement in approximate mode.",
    )
    kmedoids_temp_dir: Path | None = Field(
        default=None,
        description="Optional directory for disk-backed k-medoids temporary files.",
    )
    affinity_preference: float | None = Field(
        default=None, description="AffinityPropagation preference (similarity). Defaults to median similarity."
    )
    scaffold_use_generic: bool = Field(default=True, description="Use generic Bemis-Murcko scaffolds.")
    assignments_filename: str = Field(default="assignments.csv")
    centroids_filename: str = Field(default="centroids.csv")
    summary_filename: str = Field(default="summary.json")

    @model_validator(mode="after")
    def _validate_agglomerative(self) -> "ClusterMoleculesConfig":
        if self.id_column in {"cluster_id", "source_record", "is_centroid", "smiles", self.smiles_column}:
            raise ValueError("ID column conflicts with input or clustering output")
        if self.input_path.suffix.lower() in {".sdf", ".smi", ".smiles"} and self.smiles_column == "id":
            raise ValueError("Use a distinct SMILES column for molecular inputs")
        if self.algorithm == "agglomerative":
            if self.agglomerative_n_clusters is None and self.agglomerative_distance_threshold is None:
                raise ValueError("agglomerative requires n_clusters or distance_threshold.")
            if self.agglomerative_n_clusters is not None and self.agglomerative_distance_threshold is not None:
                raise ValueError("Provide either agglomerative_n_clusters or agglomerative_distance_threshold, not both.")
        return self


@dataclass
class ClusterResult:
    labels: np.ndarray
    centroids: dict[int, int]  # cluster label -> medoid idx
    distance_matrix: np.ndarray | None = None


@dataclass
class KMedoidsPlan:
    mode: Literal["exact_ram", "exact_disk", "approximate"]
    exact: bool
    estimated_ram_bytes: int
    estimated_disk_bytes: int
    pair_count: int
    reason: str


class ClusterMoleculesWorkflow(Workflow):  # type: ignore[misc]
    """Cluster molecules using various algorithms and save assignments/centroids."""

    tool_name = "cluster-molecules"
    section = "descriptors"

    def __init__(self, config: ClusterMoleculesConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section, "algorithm": self.config.algorithm},
        )
        job.save_metadata(run_dir / "metadata.json")
        self._write_config(run_dir / "config.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    @reported_workflow("cadd_descriptors.cluster_molecules")
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        log_path = run_dir / "worker.log"
        run_logger = logging.getLogger(__name__)
        report_stage("Molecular clustering")
        started_at = datetime.now().astimezone()
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        try:
            assignments_path, centroids_path, summary_path, planning_path, metrics = self._cluster_and_save(
                results_dir, run_logger
            )
            status = JobStatus.COMPLETED
            paths = {
                "assignments_csv": assignments_path,
                "centroids_csv": centroids_path,
                "summary_json": summary_path,
                "log": log_path,
            }
            if planning_path is not None:
                paths["planning_json"] = planning_path
        except Exception as exc:  # pragma: no cover
            run_logger.exception("Clustering failed")
            status = JobStatus.FAILED
            metrics = {"error": str(exc)}
            paths = {"log": log_path}

        result_obj = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=status,
            metrics=metrics,
            paths=paths,
        )
        result_obj.save(results_dir / "result_record.json")
        update_status(job.id, status, registry_path=self.config.registry_path)
        return result_obj

    # --- Core logic ---
    def _cluster_and_save(self, results_dir: Path, run_logger: logging.Logger):
        cfg = self.config
        df, ids, smiles_list, fps = self._load_and_featurize(run_logger)
        if not fps:
            raise ValueError("No valid molecules/fingerprints found.")

        planning_path: Path | None = None
        kmedoids_plan: KMedoidsPlan | None = None
        if cfg.algorithm == "kmedoids":
            cluster_res, kmedoids_plan = self._run_planned_kmedoids(fps, results_dir, run_logger)
            planning_path = results_dir / "planning.json"
            planning_path.write_text(json.dumps(self._plan_to_dict(kmedoids_plan), indent=2), encoding="utf-8")
        elif cfg.algorithm == "scaffold":
            cluster_res = self._scaffold_clusters(smiles_list, run_logger)
        else:
            dist_matrix, sim_matrix = self._compute_distance_matrix(fps)
            run_logger.info("Computed distance matrix of shape %s", dist_matrix.shape)
            cluster_res = self._run_algorithm(dist_matrix, sim_matrix, smiles_list, run_logger)

        labels = cluster_res.labels
        centroids = cluster_res.centroids
        members_by_cluster = self._group_member_indices(labels)
        centroid_members = set(centroids.values())

        assignments = pd.DataFrame(
            {
                "id": ids,
                "source_record": [int(i) + 1 for i in df.index],
                "smiles": smiles_list,
                "cluster_id": labels,
                "is_centroid": [i in centroid_members for i in range(len(labels))],
            }
        )
        if cfg.id_column and cfg.id_column in df.columns:
            assignments[cfg.id_column] = df[cfg.id_column].to_numpy()

        assignments_path = results_dir / cfg.assignments_filename
        assignments.to_csv(assignments_path, index=False)

        centroid_rows = []
        for cid, members in members_by_cluster.items():
            centroid_idx = centroids.get(int(cid), int(members[0])) if len(members) else -1
            centroid_rows.append(
                {
                    "cluster_id": int(cid),
                    "size": int(len(members)),
                    "centroid_smiles": smiles_list[centroid_idx] if centroid_idx >= 0 else "",
                    "centroid_id": assignments["id"].iloc[centroid_idx] if centroid_idx >= 0 else None,
                    "centroid_source_record": int(df.index[centroid_idx]) + 1 if centroid_idx >= 0 else None,
                }
            )
        centroids_path = results_dir / cfg.centroids_filename
        pd.DataFrame(centroid_rows, columns=[
            "cluster_id", "size", "centroid_smiles", "centroid_id", "centroid_source_record",
        ]).to_csv(centroids_path, index=False)

        summary = {
            "algorithm": cfg.algorithm,
            "num_molecules": len(smiles_list),
            "num_clusters": int(len(members_by_cluster)),
            "noise_count": int(np.count_nonzero(labels < 0)),
            "cluster_sizes": {int(cid): int(len(members)) for cid, members in members_by_cluster.items()},
        }
        if kmedoids_plan is not None:
            summary["kmedoids"] = self._plan_to_dict(kmedoids_plan)
        summary_path = results_dir / cfg.summary_filename
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        metrics = {
            "num_molecules": len(smiles_list),
            "num_clusters": summary["num_clusters"],
            "noise_count": summary["noise_count"],
        }
        if kmedoids_plan is not None:
            metrics["kmedoids_mode"] = kmedoids_plan.mode
            metrics["kmedoids_exact"] = str(kmedoids_plan.exact).lower()
        return assignments_path, centroids_path, summary_path, planning_path, metrics

    def _load_and_featurize(self, run_logger: logging.Logger):
        cfg = self.config
        path = cfg.input_path
        if path.suffix.lower() == ".sdf":
            df = self._load_sdf_file(path)
        elif path.suffix.lower() in {".smi", ".smiles"}:
            df = self._load_smiles_file(path)
        elif path.suffix.lower() in {".csv", ".tsv"}:
            sep = "," if path.suffix.lower() == ".csv" else "\t"
            df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, skip_blank_lines=False)
            if cfg.id_column and cfg.id_column not in df.columns:
                raise ValueError(f"Missing identifier column {cfg.id_column!r}")
        else:
            raise ValueError("Unsupported input format; use .smi, .smiles, .sdf, .csv, or .tsv")

        if cfg.smiles_column not in df.columns:
            raise ValueError(f"Column '{cfg.smiles_column}' not found; available: {list(df.columns)}")

        smiles_list: list[str] = []
        ids: list[int] = []
        fps: list[DataStructs.cDataStructs.ExplicitBitVect] = []

        fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=cfg.fingerprint_radius, fpSize=cfg.fingerprint_bits)

        for idx, smi in enumerate(df[cfg.smiles_column].astype(str).tolist()):
            mol = Chem.MolFromSmiles(smi)
            if not mol or mol.GetNumAtoms() == 0:
                continue
            fp = fp_gen.GetFingerprint(mol)
            smiles_list.append(smi)
            ids.append(idx)
            fps.append(fp)
        run_logger.info("Loaded %s valid molecules from %s", len(fps), path)
        return df.iloc[ids], ids, smiles_list, fps

    def _compute_distance_matrix(
        self,
        fps: list[DataStructs.cDataStructs.ExplicitBitVect],
        dtype: np.dtype[Any] = np.float64,
        *,
        include_similarity: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n = len(fps)
        if include_similarity:
            sims = np.zeros((n, n), dtype=dtype)
            for i in range(n):
                sims[i, i] = 1.0
                row_sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]), dtype=dtype)
                sims[i, i + 1 :] = row_sims
                sims[i + 1 :, i] = row_sims
            dist = 1.0 - sims
            return dist, sims

        dist = np.zeros((n, n), dtype=dtype)
        for i in range(n):
            row_sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]), dtype=dtype)
            row_dists = 1.0 - row_sims
            dist[i, i + 1 :] = row_dists
            dist[i + 1 :, i] = row_dists
        return dist, None

    def _run_algorithm(
        self, dist: np.ndarray, sims: np.ndarray | None, smiles_list: list[str], run_logger: logging.Logger
    ) -> ClusterResult:
        cfg = self.config
        algo = cfg.algorithm
        n = dist.shape[0]
        if algo == "butina":
            if sims is None:
                raise ValueError("Butina clustering requires a similarity matrix.")
            dist_cutoff = 1.0 - cfg.butina_cutoff
            clusters = self._butina_clusters(dist_cutoff, sims)
            labels = np.full(n, -1, dtype=int)
            centroids: dict[int, int] = {}
            for cid, cluster in enumerate(clusters):
                labels[list(cluster)] = cid
                centroids[int(cid)] = int(cluster[0])
            return ClusterResult(labels=labels, centroids=centroids, distance_matrix=dist)
        if algo == "agglomerative":
            from sklearn.cluster import AgglomerativeClustering

            model = AgglomerativeClustering(
                metric="precomputed",
                linkage="average",
                n_clusters=cfg.agglomerative_n_clusters,
                distance_threshold=cfg.agglomerative_distance_threshold,
            )
            labels = model.fit_predict(dist)
            centroids = self._cluster_medoids_from_labels(labels, dist)
            return ClusterResult(labels=labels, centroids=centroids, distance_matrix=dist)
        if algo == "dbscan":
            from sklearn.cluster import DBSCAN

            model = DBSCAN(eps=cfg.dbscan_eps, min_samples=cfg.dbscan_min_samples, metric="precomputed")
            labels = model.fit_predict(dist)
            centroids = self._cluster_medoids_from_labels(labels, dist)
            return ClusterResult(labels=labels, centroids=centroids, distance_matrix=dist)
        if algo == "hdbscan":
            try:
                import hdbscan  # type: ignore
            except ImportError as exc:  # pragma: no cover
                raise ImportError("hdbscan is required for algorithm='hdbscan'") from exc
            model = hdbscan.HDBSCAN(min_cluster_size=cfg.hdbscan_min_cluster_size, metric="precomputed")
            labels = model.fit_predict(dist)
            centroids = self._cluster_medoids_from_labels(labels, dist)
            return ClusterResult(labels=labels, centroids=centroids, distance_matrix=dist)
        if algo == "kmedoids":
            labels, medoids = self._pam_kmedoids(
                dist,
                cfg.kmedoids_n_clusters,
                batch_size=cfg.kmedoids_batch_size,
                max_iter=cfg.kmedoids_max_iter,
            )
            return ClusterResult(labels=labels, centroids=medoids, distance_matrix=dist)
        if algo == "affinity_propagation":
            from sklearn.cluster import AffinityPropagation

            if sims is None:
                raise ValueError("Affinity propagation requires a similarity matrix.")
            pref = cfg.affinity_preference
            if pref is None:
                pref = float(np.median(sims))
            sim_input = sims.copy()
            np.fill_diagonal(sim_input, 1.0)
            model = AffinityPropagation(affinity="precomputed", preference=pref, random_state=0)
            labels = model.fit_predict(sim_input)
            centroids = self._cluster_medoids_from_labels(labels, dist)
            return ClusterResult(labels=labels, centroids=centroids, distance_matrix=dist)
        if algo == "scaffold":
            return self._scaffold_clusters(smiles_list, run_logger)
        raise ValueError(f"Unknown algorithm {algo}")

    def _cluster_medoids_from_labels(self, labels: np.ndarray, dist: np.ndarray) -> dict[int, int]:
        centroids: dict[int, int] = {}
        for cid, members in self._group_member_indices(labels).items():
            if len(members) == 0 or cid == -1:
                centroids[int(cid)] = int(members[0]) if len(members) else -1
                continue
            sub = dist[np.ix_(members, members)]
            sums = sub.sum(axis=1)
            medoid_idx = members[int(np.argmin(sums))]
            centroids[int(cid)] = int(medoid_idx)
        return centroids

    def _butina_clusters(self, cutoff: float, sims: np.ndarray):
        from rdkit.ML.Cluster import Butina

        dists = []
        n = sims.shape[0]
        for i in range(1, n):
            dists.extend((1.0 - sims[i, :i]).tolist())
        clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)
        return [list(c) for c in clusters]

    def _scaffold_clusters(self, smiles_list: list[str], run_logger: logging.Logger) -> ClusterResult:
        from rdkit.Chem.Scaffolds import MurckoScaffold

        cfg = self.config
        scaffolds: list[str] = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if not mol:
                scaffolds.append("")
                continue
            core = (
                MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol))
                if cfg.scaffold_use_generic
                else MurckoScaffold.GetScaffoldForMol(mol)
            )
            scaffolds.append(Chem.MolToSmiles(core, isomericSmiles=not cfg.scaffold_use_generic))
        scaffold_to_cluster: dict[str, int] = {}
        labels = np.full(len(smiles_list), -1, dtype=int)
        centroids: dict[int, int] = {}
        cluster_id = 0
        for idx, scaf in enumerate(scaffolds):
            if scaf not in scaffold_to_cluster:
                scaffold_to_cluster[scaf] = cluster_id
                centroids[int(cluster_id)] = idx
                cluster_id += 1
            labels[idx] = scaffold_to_cluster[scaf]
        run_logger.info("Scaffold clustering produced %s clusters", len(scaffold_to_cluster))
        return ClusterResult(labels=labels, centroids=centroids)

    def _run_planned_kmedoids(
        self,
        fps: list[DataStructs.cDataStructs.ExplicitBitVect],
        results_dir: Path,
        run_logger: logging.Logger,
    ) -> tuple[ClusterResult, KMedoidsPlan]:
        cfg = self.config
        n = len(fps)
        k = cfg.kmedoids_n_clusters
        if k >= n:
            labels = np.arange(n, dtype=int)
            medoids = {int(i): int(i) for i in range(n)}
            plan = KMedoidsPlan(
                mode="exact_ram",
                exact=True,
                estimated_ram_bytes=0,
                estimated_disk_bytes=0,
                pair_count=n * (n - 1) // 2,
                reason="Requested cluster count is greater than or equal to the molecule count.",
            )
            return ClusterResult(labels=labels, centroids=medoids), plan

        plan = self._plan_kmedoids(n, k, results_dir)
        run_logger.info("Selected k-medoids mode '%s': %s", plan.mode, plan.reason)
        if plan.mode == "exact_ram":
            dist, _ = self._compute_distance_matrix(fps, dtype=np.float32, include_similarity=False)
            labels, medoids = self._pam_kmedoids(
                dist,
                k,
                batch_size=cfg.kmedoids_batch_size,
                max_iter=cfg.kmedoids_max_iter,
            )
            return ClusterResult(labels=labels, centroids=medoids), plan
        if plan.mode == "exact_disk":
            temp_dir = cfg.kmedoids_temp_dir or (results_dir / "kmedoids_tmp")
            temp_dir.mkdir(parents=True, exist_ok=True)
            dist = self._compute_distance_memmap(fps, temp_dir / "distance_matrix.float32.dat")
            labels, medoids = self._pam_kmedoids(
                dist,
                k,
                batch_size=cfg.kmedoids_batch_size,
                max_iter=cfg.kmedoids_max_iter,
            )
            return ClusterResult(labels=labels, centroids=medoids), plan

        labels, medoids = self._approximate_kmedoids(fps, k, run_logger)
        return ClusterResult(labels=labels, centroids=medoids), plan

    def _plan_kmedoids(self, n: int, k: int, results_dir: Path) -> KMedoidsPlan:
        cfg = self.config
        pair_count = n * (n - 1) // 2
        exact_matrix_bytes = n * n * np.dtype(np.float32).itemsize
        available_ram = self._available_memory_bytes()
        available_disk = self._available_disk_bytes(cfg.kmedoids_temp_dir or results_dir)
        ram_budget = (
            int(cfg.kmedoids_memory_budget_gb * 1024**3)
            if cfg.kmedoids_memory_budget_gb is not None
            else int(available_ram * 0.5)
        )
        disk_budget = (
            int(cfg.kmedoids_disk_budget_gb * 1024**3)
            if cfg.kmedoids_disk_budget_gb is not None
            else int(available_disk * 0.5)
        )

        def build_plan(mode: Literal["exact_ram", "exact_disk", "approximate"], exact: bool, reason: str) -> KMedoidsPlan:
            return KMedoidsPlan(
                mode=mode,
                exact=exact,
                estimated_ram_bytes=exact_matrix_bytes if mode == "exact_ram" else 0,
                estimated_disk_bytes=exact_matrix_bytes if mode == "exact_disk" else 0,
                pair_count=pair_count,
                reason=reason,
            )

        if cfg.kmedoids_mode != "auto":
            exact = cfg.kmedoids_mode != "approximate"
            return build_plan(cfg.kmedoids_mode, exact, "Mode forced by configuration.")

        if (
            n <= cfg.kmedoids_max_exact_n
            and pair_count <= cfg.kmedoids_max_exact_pairs
            and exact_matrix_bytes <= ram_budget
        ):
            return build_plan(
                "exact_ram",
                True,
                f"In-memory exact k-medoids fits the configured size and RAM budget ({exact_matrix_bytes} bytes).",
            )

        if (
            n <= cfg.kmedoids_max_exact_disk_n
            and pair_count <= cfg.kmedoids_max_exact_disk_pairs
            and exact_matrix_bytes <= disk_budget
        ):
            return build_plan(
                "exact_disk",
                True,
                f"Disk-backed exact k-medoids fits the configured size and temp-disk budget ({exact_matrix_bytes} bytes).",
            )

        return build_plan(
            "approximate",
            False,
            "Dataset exceeds the configured exact k-medoids RAM/disk thresholds; using sparse mini-batch approximation.",
        )

    def _plan_to_dict(self, plan: KMedoidsPlan) -> dict[str, Any]:
        return {
            "mode": plan.mode,
            "exact": plan.exact,
            "estimated_ram_bytes": plan.estimated_ram_bytes,
            "estimated_disk_bytes": plan.estimated_disk_bytes,
            "pair_count": plan.pair_count,
            "reason": plan.reason,
        }

    def _compute_distance_memmap(
        self,
        fps: list[DataStructs.cDataStructs.ExplicitBitVect],
        path: Path,
    ) -> np.memmap:
        n = len(fps)
        dist = np.memmap(path, dtype=np.float32, mode="w+", shape=(n, n))
        for i in range(n):
            dist[i, i] = 0.0
            row_sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]), dtype=np.float32)
            row_dists = 1.0 - row_sims
            dist[i, i + 1 :] = row_dists
            dist[i + 1 :, i] = row_dists
        dist.flush()
        return dist

    def _approximate_kmedoids(
        self,
        fps: list[DataStructs.cDataStructs.ExplicitBitVect],
        k: int,
        run_logger: logging.Logger,
    ) -> tuple[np.ndarray, dict[int, int]]:
        from scipy import sparse
        from sklearn.cluster import MiniBatchKMeans

        cfg = self.config
        n = len(fps)
        if k >= n:
            labels = np.arange(n, dtype=int)
            medoids = {int(i): int(i) for i in range(n)}
            return labels, medoids

        run_logger.info("Building sparse fingerprint matrix for approximate k-medoids.")
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []
        for fp in fps:
            on_bits = list(fp.GetOnBits())
            indices.extend(on_bits)
            data.extend([1.0] * len(on_bits))
            indptr.append(len(indices))
        matrix = sparse.csr_matrix(
            (
                np.asarray(data, dtype=np.float32),
                np.asarray(indices, dtype=np.int32),
                np.asarray(indptr, dtype=np.int64),
            ),
            shape=(n, cfg.fingerprint_bits),
            dtype=np.float32,
        )

        batch_size = min(n, cfg.kmedoids_minibatch_size)
        run_logger.info("Running MiniBatchKMeans approximation with batch_size=%s.", batch_size)
        model = MiniBatchKMeans(
            n_clusters=k,
            batch_size=batch_size,
            random_state=0,
            n_init=1,
            reassignment_ratio=0.01,
        )
        labels = model.fit_predict(matrix)
        centers = model.cluster_centers_.astype(np.float32, copy=False)
        center_norms = np.einsum("ij,ij->i", centers, centers)
        row_norms = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()

        medoids: dict[int, int] = {}
        members_by_cluster = self._group_member_indices(labels)
        for cid, members in members_by_cluster.items():
            if len(members) <= cfg.kmedoids_local_refine_limit:
                medoids[int(cid)] = self._local_medoid_from_fingerprints(fps, members)
                continue
            center = centers[int(cid)]
            scores = row_norms[members] - 2.0 * np.asarray(matrix[members].dot(center)).ravel() + center_norms[int(cid)]
            medoids[int(cid)] = int(members[int(np.argmin(scores))])
        return labels.astype(int, copy=False), medoids

    def _local_medoid_from_fingerprints(
        self,
        fps: list[DataStructs.cDataStructs.ExplicitBitVect],
        members: np.ndarray,
    ) -> int:
        if len(members) == 0:
            return -1
        if len(members) == 1:
            return int(members[0])

        member_indices = [int(idx) for idx in members]
        member_fps = [fps[idx] for idx in member_indices]
        best_idx = member_indices[0]
        best_sum = float("inf")
        for idx in member_indices:
            sims = DataStructs.BulkTanimotoSimilarity(fps[idx], member_fps)
            dist_sum = float(len(member_fps) - np.sum(np.asarray(sims, dtype=np.float32)))
            if dist_sum < best_sum:
                best_sum = dist_sum
                best_idx = idx
        return int(best_idx)

    def _pam_kmedoids(
        self,
        dist: np.ndarray | np.memmap,
        k: int,
        *,
        batch_size: int,
        max_iter: int,
    ) -> tuple[np.ndarray, dict[int, int]]:
        """Lightweight PAM (Partitioning Around Medoids) using a precomputed distance matrix."""
        rng = np.random.default_rng(0)
        n = dist.shape[0]
        if k >= n:
            labels = np.arange(n, dtype=int)
            medoids = {int(i): int(i) for i in range(n)}
            return labels, medoids
        medoids_idx = rng.choice(n, size=k, replace=False)
        labels = self._assign_to_medoids(dist, medoids_idx, batch_size)
        curr_cost = self._assignment_cost(dist, labels, batch_size)

        for _ in range(max_iter):
            improved = False
            medoid_set = set(int(idx) for idx in medoids_idx)
            for i in range(n):
                if i in medoid_set:
                    continue
                for j in range(k):
                    trial = medoids_idx.copy()
                    trial[j] = i
                    trial_labels = self._assign_to_medoids(dist, trial, batch_size)
                    trial_cost = self._assignment_cost(dist, trial_labels, batch_size)
                    if trial_cost + 1e-9 < curr_cost:
                        medoids_idx = trial
                        labels = trial_labels
                        curr_cost = float(trial_cost)
                        improved = True
                        medoid_set = set(int(idx) for idx in medoids_idx)
            if not improved:
                break

        label_ids = {m: idx for idx, m in enumerate(medoids_idx)}
        labels_final = np.array([label_ids[l] for l in labels], dtype=int)
        medoids = {int(idx): int(m) for idx, m in enumerate(medoids_idx)}
        return labels_final, medoids

    def _assign_to_medoids(
        self,
        dist: np.ndarray | np.memmap,
        medoids_idx: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        n = dist.shape[0]
        assigned = np.empty(n, dtype=int)
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            dists = np.asarray(dist[start:stop, medoids_idx], dtype=np.float32)
            assigned[start:stop] = medoids_idx[np.argmin(dists, axis=1)]
        return assigned

    def _assignment_cost(self, dist: np.ndarray | np.memmap, labels: np.ndarray, batch_size: int) -> float:
        total = 0.0
        n = dist.shape[0]
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rows = np.arange(start, stop)
            total += float(np.asarray(dist[rows, labels[start:stop]], dtype=np.float32).sum())
        return total

    def _group_member_indices(self, labels: np.ndarray) -> dict[int, np.ndarray]:
        if len(labels) == 0:
            return {}
        order = np.argsort(labels, kind="stable")
        sorted_labels = labels[order]
        unique_labels, start_idx = np.unique(sorted_labels, return_index=True)
        members_by_cluster: dict[int, np.ndarray] = {}
        for pos, cid in enumerate(unique_labels):
            if cid < 0:  # Unassigned density-clustering noise has no representative.
                continue
            start = int(start_idx[pos])
            stop = int(start_idx[pos + 1]) if pos + 1 < len(start_idx) else len(order)
            members_by_cluster[int(cid)] = order[start:stop]
        return members_by_cluster

    def _available_memory_bytes(self) -> int:
        if hasattr(os, "sysconf"):
            try:
                page_size = int(os.sysconf("SC_PAGE_SIZE"))
                avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
                return page_size * avail_pages
            except (ValueError, OSError):
                pass
        return 0

    def _available_disk_bytes(self, path: Path) -> int:
        try:
            return int(shutil.disk_usage(path).free)
        except FileNotFoundError:
            path.mkdir(parents=True, exist_ok=True)
            return int(shutil.disk_usage(path).free)

    # --- utilities ---
    def _load_smiles_file(self, path: Path) -> pd.DataFrame:
        smiles = []
        ids = []
        with open(path, "r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                smi = parts[0]
                smiles.append(smi)
                ids.append(idx)
        return pd.DataFrame({self.config.smiles_column: smiles, "id": ids}, index=ids)

    def _load_sdf_file(self, path: Path) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        positions: list[int] = []
        supplier = Chem.SDMolSupplier(str(path), removeHs=False)
        for index, molecule in enumerate(supplier):
            if molecule is None:
                continue
            record: dict[str, Any] = {
                self.config.smiles_column: Chem.MolToSmiles(molecule),
                "id": index,
            }
            if self.config.id_column:
                if molecule.HasProp(self.config.id_column):
                    record[self.config.id_column] = molecule.GetProp(self.config.id_column)
                elif molecule.HasProp("_Name"):
                    record[self.config.id_column] = molecule.GetProp("_Name")
                else:
                    record[self.config.id_column] = str(index)
            records.append(record)
            positions.append(index)
        return pd.DataFrame(records, index=positions)

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        return default_run_directory(Path("runs"), job_id)

    def _write_config(self, path: Path) -> None:
        data = self.config.model_dump()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
