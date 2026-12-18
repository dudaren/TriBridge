#!/usr/bin/env bash
# Run the final experiments sequentially on one CUDA GPU. Use --dry-run to list commands.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
case "${1:-}" in
  --dry-run) dry=1 ;;
  "") dry=0 ;;
  *) echo "Usage: bash reproduce.sh [--dry-run]" >&2; exit 2 ;;
esac
unset CR_DRY
export CR_NSEEDS=10 PYTHONHASHSEED=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

run() {
  if ((dry)); then printf '%q ' "$PY" "$@"; printf '\n'
  else "$PY" "$@"
  fi
}

if ((!dry)); then
  mkdir -p outputs/cr_aggregate
  for gate in gate_thresholds{,_lastfm,_twitch}.json; do
    if [[ ! -f outputs/$gate ]]; then
      cp "cr/$gate" "outputs/$gate"
    elif ! cmp -s "cr/$gate" "outputs/$gate"; then
      echo "Gate thresholds differ in outputs/$gate. Use a fresh outputs directory." >&2
      exit 1
    fi
  done
  "$PY" - <<'PY'
from tribridge.casestudy import DATA
from tribridge.semisynthetic import SOURCES
from tribridge.seed_utils import get_device
files = [SOURCES[d][k] for d in ("lastfm", "twitch") for k in ("edges", "features")]
files += [DATA / "0422survey.dta", DATA / "0422allinforawnet.dta"]
missing = [str(p) for p in files if not p.is_file()]
if missing:
    raise SystemExit("Missing inputs:\n" + "\n".join(missing))
get_device()
PY
fi

methods=(tribridge joint_pci separate_pci naive_gnn attn_gnn gdis oracle)
regimes=(reference peer_medium peer_weak peer_missing)
cell() {
  local group=$1 dataset=$2 regime=$3 method=$4 seed=$5
  shift 5
  case "$group/$method" in
    main/oracle) group=oracle; set -- "$@" --no-npz ;;
    main/tribridge|stress/tribridge) set -- "$@" --skip-sets ;;
    */joint_pci) set -- "$@" --joint-eps= --joint-set-channels= ;;
  esac
  run cr/run_cr.py --method "$method" --dataset "$dataset" --regime "$regime" \
    --seed "$seed" --outdir "outputs/cr_$group" "$@"
}

# Generate all PCI cells, including the ones originally reused from earlier runs.
for seed in {1000..1009}; do
  for dataset in synthetic lastfm twitch; do
    for regime in "${regimes[@]}"; do
      for method in "${methods[@]}"; do
        cell main "$dataset" "$regime" "$method" "$seed"
      done
    done
  done
  for regime in spillover_peer_missing uncovered_shared invalid_peer_proxy mapping_weighted; do
    for method in "${methods[@]}"; do
      cell stress synthetic "$regime" "$method" "$seed"
    done
  done
  for regime in "${regimes[@]}"; do
    for variant in no_baseline no_buffer; do
      cell ablation synthetic "$regime" tribridge "$seed" --ablate "$variant" --tag "$variant"
    done
  done
done

for seed in {1000..1004}; do
  for regime in reference peer_missing; do
    for radius in 1 2; do
      cell buffer synthetic "$regime" tribridge "$seed" --n 6000 --num-comm 30 \
        --folds 30 --buffer-radius "$radius" --tag "r$radius" --skip-sets
    done
  done
done

for i in {0..4}; do
  run cr/run_case_cr.py --proxies pre --messages none --init "$i"
  run cr/run_case_strict.py --init "$i"
done
run cr/run_case_baselines.py
run cr/case_benchmarks.py

(
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
  for seed in {1000..1004}; do
    for method in "${methods[@]}"; do
      cell timing synthetic reference "$method" "$seed" --no-npz
    done
  done
)
run cr/latent_corr.py
run cr/make_cr_artifacts.py
