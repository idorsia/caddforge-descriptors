"""Opt-in million-record qualification without native scientific scoring."""
import json
import os
import tracemalloc

import pytest

from cadd_descriptors.phesa.workflow import PhesaConfig
from cadd_descriptors.phesa.distribution import prepare


@pytest.mark.skipif(os.environ.get("CADDFORGE_SCALE_TEST") != "1", reason="Explicit million-record qualification")
def test_million_candidates_have_bounded_preparation_memory(tmp_path):
    # Normal submission resolves the plugin before preparation; exclude its
    # one-time imports from the library-size memory measurement.
    from cadd_descriptors.tool import PhesaTool
    assert PhesaTool.split_contracts
    source = tmp_path / "million.smi"
    with source.open("w") as stream:
        stream.writelines("CCO repeated\n" for _ in range(1_000_000))
    cfg = PhesaConfig(reference_smiles="CCO", candidate_smiles_file=source,
                      distribution={"enabled": True, "chunk_size": 10000})
    tracemalloc.start()
    chunks = count = 0
    for chunk in prepare(cfg, tmp_path / "chunks", cfg.distribution):
        chunks += 1
        with chunk.candidate_records_manifest.open() as stream:
            for line in stream:
                record = json.loads(line)
                count += 1
                assert record["candidate_id"] == ("repeated" if count == 1 else f"repeated_{count - 1}")
                assert record["source_record_index"] == count
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert (chunks, count) == (100, 1_000_000)
    assert peak < 16 * 1024 * 1024
