#!/usr/bin/env bash
# Clone and build a pinned BLIS stack (upstream blis-config-search SETUP.md §1–2) into DEST. Go >= 1.27.2.
# STACK is v0.15.0 (the default), v0.14.0, v0.16.0 or v0.20.0; its pins must match config_forage/blis/stacks.py, which
# CachedRunner checks the binary and checkouts against (runner.check_binary). Use one DEST per stack.
# Idempotent: existing clones are kept (not re-cloned) but their commits are still verified;
# the binary is built if missing or older than the checkout's Go sources. Prints the four BLIS_* exports on success.
#
#   scripts/setup_blis.sh ../blis-stack-v015            # v0.15.0
#   scripts/setup_blis.sh ../blis-stack-v014 v0.14.0    # replay v0.14.0 results
#   scripts/setup_blis.sh ../blis-stack-v016 v0.16.0    # BLIS v0.16.0
#   scripts/setup_blis.sh ../blis-stack-v020 v0.20.0    # BLIS v0.20.0
#
# v0.16.0 prices with the catalog and registry embedded in the binary (blis-substrate, pinned in its
# go.mod), so there is no catalog or registry clone to price with: BLIS_CATALOG and BLIS_REGISTRY point
# into a blis-substrate checkout at that tag, which config-forage reads workload presets and model
# graphs from (the same data BLIS embeds). From v0.19.0 the substrate is a directory of inference-sim
# itself, so v0.20.0 needs no second clone: BLIS_CATALOG and BLIS_REGISTRY point into
# inference-sim/substrate, at the release tag.
set -euo pipefail

DEST=${1:?usage: setup_blis.sh DEST [v0.14.0|v0.15.0|v0.16.0|v0.20.0]}
STACK=${2:-v0.15.0}
case "$STACK" in
  v0.14.0)
    SIM_SHA=f2ba6bb1c189ed5a56933cfa3d0927eae3836ee9   # release v0.14.0 (kernel v0.4.0, blis-vllm v0.32.0 in go.mod)
    CATALOG_TAG=0.3.0                                   # the release's documented compatible catalog
    REGISTRY_TAG=v0.2.0 ;;                              # carries cost-model-memory (v0.1.1 or later)
  v0.15.0)
    SIM_SHA=762f1605ff27cd825d6b2cb2d9e991cd4b864c91   # release v0.15.0 (kernel v0.5.0, blis-vllm v0.32.0-blis.1)
    CATALOG_TAG=0.5.0
    REGISTRY_TAG=v0.3.0 ;;                              # carries cost-model-fabric
  v0.16.0)
    SIM_SHA=3f4998e28f922611a2d21d5c7ffe18a5272fe114   # release v0.16.0 (blis-substrate v0.13.0, blis-vllm v0.32.0-blis.2)
    SUBSTRATE_TAG=v0.13.0 ;;                            # embedded catalog and registry; must match go.mod
  v0.20.0)
    SIM_SHA=3f4234d44395cc0f084a4e7e832047e683d7fbdf   # release v0.20.0 (vLLM 0.34.0, substrate in-tree)
    IN_TREE_SUBSTRATE=1 ;;
  *) echo "unknown stack $STACK; expected v0.14.0, v0.15.0, v0.16.0 or v0.20.0" >&2; exit 2 ;;
esac
SIM_TAG=$STACK
GH=https://github.com/inference-sim

mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)

clone() {  # clone REPO TAG -- skipped if the directory exists
  local repo=$1 tag=$2
  if [[ -d "$DEST/$repo/.git" ]]; then
    echo "skip clone: $DEST/$repo exists" >&2
  else
    git clone --branch "$tag" --depth 1 "$GH/$repo.git" "$DEST/$repo" >&2
  fi
}

check_tag() {  # check_tag REPO TAG -- HEAD must be the tagged commit
  local repo=$1 tag=$2 head tagged
  head=$(git -C "$DEST/$repo" rev-parse HEAD)
  tagged=$(git -C "$DEST/$repo" rev-parse "refs/tags/$tag^{commit}" 2>/dev/null || true)
  if [[ "$head" != "$tagged" ]]; then
    echo "$repo: HEAD $head is not tag $tag (${tagged:-tag missing}) -- aborting" >&2
    exit 1
  fi
}

clone inference-sim "$SIM_TAG"
# The release tag is not immutable upstream: verify it still resolves to the pinned commit.
HEAD_SHA=$(git -C "$DEST/inference-sim" rev-parse HEAD)
if [[ "$HEAD_SHA" != "$SIM_SHA" ]]; then
  echo "inference-sim HEAD is $HEAD_SHA, expected $SIM_SHA ($SIM_TAG) -- aborting" >&2
  exit 1
fi
BIN="$DEST/inference-sim/blis"
STALE=""
if [[ -x "$BIN" ]]; then  # rebuild if any Go source or go.mod/go.sum is newer than the binary
  STALE=$(find "$DEST/inference-sim" \( -name '*.go' -o -name go.mod -o -name go.sum \) -newer "$BIN" \
          -print -quit)
fi
if [[ -x "$BIN" && -z "$STALE" ]]; then
  echo "skip build: $BIN exists and is newer than the source" >&2
else
  [[ -n "$STALE" ]] && echo "rebuild: $STALE is newer than $BIN" >&2
  (cd "$DEST/inference-sim" && go build -o blis main.go) >&2
fi

if [[ -n "${IN_TREE_SUBSTRATE:-}" ]]; then
  check_tag inference-sim "$SIM_TAG"     # the catalog/registry checks run `git describe` in substrate/
  CATALOG_DIR=$DEST/inference-sim/substrate/catalog
  REGISTRY_DIR=$DEST/inference-sim/substrate/registry
elif [[ -n "${SUBSTRATE_TAG:-}" ]]; then
  GOMOD=$(awk '$1 == "github.com/inference-sim/blis-substrate" {print $2}' "$DEST/inference-sim/go.mod")
  if [[ "$GOMOD" != "$SUBSTRATE_TAG" ]]; then
    echo "inference-sim go.mod pins blis-substrate ${GOMOD:-nothing}, expected $SUBSTRATE_TAG -- aborting" >&2
    exit 1
  fi
  clone blis-substrate "$SUBSTRATE_TAG"; check_tag blis-substrate "$SUBSTRATE_TAG"
  CATALOG_DIR=$DEST/blis-substrate/catalog
  REGISTRY_DIR=$DEST/blis-substrate/registry
else
  clone blis-catalog "$CATALOG_TAG";  check_tag blis-catalog "$CATALOG_TAG"
  clone blis-registry "$REGISTRY_TAG"; check_tag blis-registry "$REGISTRY_TAG"
  CATALOG_DIR=$DEST/blis-catalog
  REGISTRY_DIR=$DEST/blis-registry
fi

echo "export BLIS_BIN=$DEST/inference-sim/blis"
echo "export BLIS_CATALOG=$CATALOG_DIR"
echo "export BLIS_REGISTRY=$REGISTRY_DIR"
echo "export BLIS_SCENARIOS=\${BLIS_SCENARIOS:-/tmp/cf-scenarios}"
