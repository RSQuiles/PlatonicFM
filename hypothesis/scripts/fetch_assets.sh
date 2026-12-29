#!/usr/bin/env bash
# Fetch every model weight / data file the cluster cannot download itself.
# Run on a machine WITH internet (Linux, macOS or WSL), inside the platonic_align env
# (needs: curl, tar, python with huggingface_hub + gdown; `pip install -e ".[analysis,census]" huggingface_hub gdown`).
#
#   bash scripts/fetch_assets.sh            # everything
#   bash scripts/fetch_assets.sh uce tf     # only some groups: geneformer scgpt uce tf orthologs replogle
#
# Idempotent: finished files are skipped, partial curl downloads resume. Ends with an OK/MISSING table.
# Sources (checked against upstream code/READMEs, Dec 2026):
#   Geneformer        huggingface.co/ctheodoris/Geneformer (model folders + geneformer/ package dictionaries)
#   scGPT whole-human Google Drive folder from the scGPT README
#   UCE               figshare ids used by UCE evaluate.py check_paths() + 33-layer file 43423236 (README)
#   TranscriptFormer  czi-transcriptformer.s3.amazonaws.com/weights/<model>.tar.gz (transcriptformer download)
#   scFoundation      SharePoint folder in scFoundation/model/README.md -> manual (browser only)
#   Replogle K562     scPerturb Zenodo record 7041849
#   Orthologs         Ensembl BioMart (platonic_align.data.orthologs)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT="${CKPT:-$ROOT/checkpoints}"
RAW="${RAW:-$ROOT/data/raw}"
PY="${PYTHON:-python}"
GROUPS_SEL="${*:-geneformer scgpt uce tf orthologs replogle}"
mkdir -p "$CKPT" "$RAW"

want() { [[ " $GROUPS_SEL " == *" $1 "* ]]; }
log() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# curl with resume; writes to .part then renames, so a finished file is never half-written
fetch() {
  local url="$1" dest="$2"
  [ -s "$dest" ] && { echo "  have $(basename "$dest")"; return 0; }
  mkdir -p "$(dirname "$dest")"
  echo "  get  $(basename "$dest")  <- $url"
  curl -fL --retry 5 --retry-delay 10 -C - -o "$dest.part" "$url" || return 1
  if [ ! -s "$dest.part" ]; then   # e.g. figshare answers scripted clients with an empty 202 (bot challenge)
    rm -f "$dest.part"; echo "  FAILED (empty response) $(basename "$dest")"; return 1
  fi
  mv "$dest.part" "$dest"
}

md5ok() { [ -s "$1" ] && [ "$(md5sum "$1" | cut -d' ' -f1)" = "$2" ]; }

# ---------------------------------------------------------------------------- Geneformer
if want geneformer; then
  log "Geneformer -> $CKPT/Geneformer"
  "$PY" - "$CKPT/Geneformer" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    "ctheodoris/Geneformer", local_dir=sys.argv[1],
    allow_patterns=["Geneformer-V1-10M/*", "Geneformer-V2-104M/*", "Geneformer-V2-316M/*",
                    "geneformer/**", "setup.py", "pyproject.toml", "requirements.txt", "MANIFEST.in", "README.md"],
    ignore_patterns=["*/pytorch_model.bin"],   # V1 ships both .bin and .safetensors
)
EOF
fi

# ---------------------------------------------------------------------------- scGPT
if want scgpt; then
  log "scGPT whole-human -> $CKPT/scGPT_human"
  if [ -s "$CKPT/scGPT_human/best_model.pt" ]; then echo "  have best_model.pt"
  else "$PY" -m gdown --folder "https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y" \
         -O "$CKPT/scGPT_human" || echo "  gdown failed: download the folder manually (see README)"
  fi
fi

# ---------------------------------------------------------------------------- UCE
if want uce; then
  # figshare article 24320806 ("Universal Cell Embedding Model Files"); ids/md5 from api.figshare.com.
  # figshare currently blocks scripted downloads (AWS WAF challenge), so this usually ends in the manual
  # instructions below: download the files in a browser, put them in place, re-run `fetch_assets.sh uce`
  # to verify checksums and unpack protein_embeddings.
  log "UCE -> $CKPT/UCE"
  MF="$CKPT/UCE/model_files"; mkdir -p "$MF"
  UCE_MANUAL=0
  while read -r id name md5 dest; do
    target="$CKPT/UCE/$dest"
    if [ "$name" = protein_embeddings.tar.gz ] && [ -d "$MF/protein_embeddings" ]; then echo "  have protein_embeddings/"; continue; fi
    if md5ok "$target" "$md5"; then echo "  ok   $name (md5)"; continue; fi
    [ -s "$target" ] && { echo "  BAD md5 $name: removing"; rm -f "$target"; }
    fetch "https://figshare.com/ndownloader/files/$id" "$target" && md5ok "$target" "$md5" || UCE_MANUAL=1
  done <<'LIST'
42706558 species_chrom.csv          42a9b5871b1ed955fd05414b3ab89081 model_files/species_chrom.csv
42706555 species_offsets.pkl        ddf9143508857e62607f323b338ff383 model_files/species_offsets.pkl
42706585 all_tokens.torch           3523ea431c403f95701b6eeb0c30b997 model_files/all_tokens.torch
42706576 4layer_model.torch         3e2f59d6da6eaa5396aa297edfcec08f model_files/4layer_model.torch
42715213 protein_embeddings.tar.gz  6756d7fa8348e0f70b5e5b11e324f023 model_files/protein_embeddings.tar.gz
43423236 33l_8ep_1024t_1280.torch   eed62d4fe51873c87bcf9660faa07707 33l_8ep_1024t_1280.torch
LIST
  if [ ! -d "$MF/protein_embeddings" ] && md5ok "$MF/protein_embeddings.tar.gz" 6756d7fa8348e0f70b5e5b11e324f023; then
    echo "  unpacking protein_embeddings.tar.gz"
    tar -xzf "$MF/protein_embeddings.tar.gz" -C "$MF" && rm -f "$MF/protein_embeddings.tar.gz"
  fi
fi

# ---------------------------------------------------------------------------- TranscriptFormer
if want tf; then
  log "TranscriptFormer -> $CKPT/transcriptformer"
  for m in tf_sapiens tf_exemplar tf_metazoa; do
    if [ -d "$CKPT/transcriptformer/$m" ]; then echo "  have $m"; continue; fi
    fetch "https://czi-transcriptformer.s3.amazonaws.com/weights/$m.tar.gz" "$CKPT/transcriptformer/$m.tar.gz" \
      && tar -xzf "$CKPT/transcriptformer/$m.tar.gz" -C "$CKPT/transcriptformer" \
      && rm -f "$CKPT/transcriptformer/$m.tar.gz"
  done
fi

# ---------------------------------------------------------------------------- data
if want orthologs; then
  log "mouse-human orthologs -> $RAW/orthologs_mouse_human.tsv"
  [ -s "$RAW/orthologs_mouse_human.tsv" ] && echo "  have table" || \
    "$PY" -c "import sys; from pathlib import Path; from platonic_align.data.orthologs import download_orthologs; download_orthologs(Path(sys.argv[1]))" \
      "$RAW/orthologs_mouse_human.tsv"
fi
if want replogle; then
  log "Replogle K562 essential -> $RAW"
  fetch "https://zenodo.org/records/7041849/files/ReplogleWeissman2022_K562_essential.h5ad?download=1" \
    "$RAW/ReplogleWeissman2022_K562_essential.h5ad"
fi

# ---------------------------------------------------------------------------- summary
log "summary"
check() { if [ -e "$2" ]; then printf '  OK       %-22s %s\n' "$1" "$2"; else printf '  MISSING  %-22s %s\n' "$1" "$2"; fi; }
check geneformer-v1-10m  "$CKPT/Geneformer/Geneformer-V1-10M/model.safetensors"
check geneformer-v2-104m "$CKPT/Geneformer/Geneformer-V2-104M/model.safetensors"
check geneformer-v2-316m "$CKPT/Geneformer/Geneformer-V2-316M/model.safetensors"
check geneformer-pkg     "$CKPT/Geneformer/setup.py"
check scgpt-human        "$CKPT/scGPT_human/best_model.pt"
check scfoundation-100m  "$CKPT/scFoundation/models.ckpt"
check uce-model-files    "$CKPT/UCE/model_files/protein_embeddings"
check uce-4l             "$CKPT/UCE/model_files/4layer_model.torch"
check uce-33l            "$CKPT/UCE/33l_8ep_1024t_1280.torch"
check tf-sapiens         "$CKPT/transcriptformer/tf_sapiens"
check tf-exemplar        "$CKPT/transcriptformer/tf_exemplar"
check tf-metazoa         "$CKPT/transcriptformer/tf_metazoa"
check orthologs          "$RAW/orthologs_mouse_human.tsv"
check replogle           "$RAW/ReplogleWeissman2022_K562_essential.h5ad"
if [ "${UCE_MANUAL:-0}" = 1 ]; then
  echo
  echo "  UCE: figshare refused the scripted download. In a browser open"
  echo "    https://figshare.com/articles/dataset/Universal_Cell_Embedding_Model_Files/24320806"
  echo "  and download species_chrom.csv, species_offsets.pkl, all_tokens.torch, 4layer_model.torch and"
  echo "  protein_embeddings.tar.gz into $CKPT/UCE/model_files/, and 33l_8ep_1024t_1280.torch into $CKPT/UCE/."
  echo "  Then re-run: bash scripts/fetch_assets.sh uce   (checks md5 sums, unpacks protein_embeddings)"
fi
if [ ! -s "$RAW/ReplogleWeissman2022_K562_essential.h5ad" ]; then
  echo
  echo "  Replogle: Zenodo refused the scripted download (HTTP 403). In a browser open"
  echo "    https://zenodo.org/records/7041849   (scPerturb)"
  echo "  download ReplogleWeissman2022_K562_essential.h5ad (1.5 GB) into $RAW/"
fi
if [ ! -e "$CKPT/scFoundation/models.ckpt" ]; then
  echo
  echo "  scFoundation is browser-only: open the SharePoint link in scFoundation/model/README.md"
  echo "  (https://hopebio2020.sharepoint.com/:f:/s/PublicSharedfiles/IgBlEJ72TBE5Q76AmgXbgjXiAR69fzcrgzqgUYdSThPLrqk)"
  echo "  and save models.ckpt to $CKPT/scFoundation/models.ckpt"
fi
