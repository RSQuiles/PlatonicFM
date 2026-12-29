"""Mouse -> human one-to-one ortholog mapping for human-only models on mouse probe sets.

The table is fetched once from Ensembl BioMart and cached as TSV with columns
``mouse_ensembl, human_ensembl, human_symbol``.
"""

from __future__ import annotations

import logging
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

_BIOMART = "https://www.ensembl.org/biomart/martservice?query="
_QUERY = (
    '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
    '<Query virtualSchemaName="default" formatter="TSV" header="1" uniqueRows="1" datasetConfigVersion="0.6">'
    '<Dataset name="mmusculus_gene_ensembl" interface="default">'
    '<Attribute name="ensembl_gene_id"/>'
    '<Attribute name="hsapiens_homolog_ensembl_gene"/>'
    '<Attribute name="hsapiens_homolog_associated_gene_name"/>'
    '<Attribute name="hsapiens_homolog_orthology_type"/>'
    "</Dataset></Query>"
)


def download_orthologs(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("querying Ensembl BioMart for mouse-human orthologs")
    with urllib.request.urlopen(_BIOMART + urllib.parse.quote(_QUERY), timeout=600) as r:
        raw = r.read().decode()
    rows = [l.split("\t") for l in raw.strip().splitlines()]
    df = pd.DataFrame(rows[1:], columns=["mouse_ensembl", "human_ensembl", "human_symbol", "type"])
    df = df[df["type"] == "ortholog_one2one"].drop(columns="type")
    df.to_csv(dest, sep="\t", index=False)
    return dest


def load_orthologs(path: Path) -> pd.DataFrame:
    if not path.exists():
        try:
            download_orthologs(path)
        except OSError as e:  # URLError, timeouts: typical on offline compute nodes
            raise FileNotFoundError(
                f"ortholog table {path} is missing and Ensembl BioMart is unreachable ({e}). Fetch it on a machine "
                "with internet (bash scripts/fetch_assets.sh orthologs) and copy it to this path.") from e
    return pd.read_csv(path, sep="\t")


def map_to_human(adata, table: pd.DataFrame):
    """Restrict a mouse AnnData (Ensembl var_names) to one-to-one orthologs, relabelled with human ids/symbols."""
    m = table.drop_duplicates("mouse_ensembl").drop_duplicates("human_ensembl").set_index("mouse_ensembl")
    keep = adata.var_names.isin(m.index)
    out = adata[:, keep].copy()
    hits = m.loc[out.var_names]
    out.var = pd.DataFrame({"ensembl_id": hits["human_ensembl"].to_numpy(),
                            "gene_symbol": hits["human_symbol"].fillna("").to_numpy(),
                            "mouse_ensembl": out.var_names.to_numpy()},
                           index=hits["human_ensembl"].to_numpy())
    log.info("ortholog mapping kept %d / %d genes", out.n_vars, adata.n_vars)
    return out
