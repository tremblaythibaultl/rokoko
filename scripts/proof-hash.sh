#!/usr/bin/env bash
# Usage: ./scripts/proof-hash.sh [--base=REV] [--rings=LIST] [--sets=LIST] [--runs=N] [--dir=PATH]
#                                [--features=LIST]
# Check that the working tree produces byte-identical proofs to a baseline revision.
#
# The binary writes its wire proof to $ROKOKO_PROOF_OUT once the proof is complete, a hook in
# src/protocol/parties/executor.rs that the working tree must already contain. The baseline is
# checked out in a temporary git worktree; one that predates the hook gets it from
# scripts/proof-hash.patch and nothing else. Each ring, checkout and --features value gets its own
# --target-dir under --dir, kept between runs. Every set runs --runs times per checkout, so a
# nondeterministic proof shows up as a mismatch within one checkout.
#
# Defaults: --base = merge-base of HEAD and origin/main, --rings=rings/default.toml,rings/n128_d4.toml,
# --sets=p-26,p-28, --runs=2, --dir=${TMPDIR:-/tmp}/rokoko-proof-hash, --features = none.
# --features=LIST is passed as --features LIST to the build of both checkouts.
# Environment: CARGO is the cargo command, "cargo +nightly" by default; set e.g. CARGO=cargo where
# the toolchain does not come from rustup.
# Exit status: 0 if every hash matches, 1 if one differs, 2 on any error (usage, git, build, run).

set -euo pipefail

die() { echo "$*" >&2; exit 2; }
# Status 1 is kept for a hash that differs: a failure not handled below exits 2 as well.
trap 'die "proof-hash.sh failed at line $LINENO"' ERR

repo=$(git rev-parse --show-toplevel) || die "not inside a git working tree"
patch=$repo/scripts/proof-hash.patch
hook_file=src/protocol/parties/executor.rs
base='' rings='rings/default.toml,rings/n128_d4.toml' sets='p-26,p-28' runs=2 features=''
dir=${TMPDIR:-/tmp}/rokoko-proof-hash
for arg; do
  case $arg in
    --base=*) base=${arg#*=} ;;
    --rings=*) rings=${arg#*=} ;;
    --sets=*) sets=${arg#*=} ;;
    --runs=*) runs=${arg#*=} ;;
    --dir=*) dir=${arg#*=} ;;
    --features=*) features=${arg#*=} ;;
    -h|--help) awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done
[[ $runs =~ ^[1-9][0-9]*$ ]] || die "--runs must be a positive integer"

if [ -n "$base" ]; then
  chosen="--base=$base"
else
  chosen='merge-base of HEAD and origin/main'
  git -C "$repo" rev-parse --verify --quiet 'origin/main^{commit}' > /dev/null \
    || die "there is no origin/main to take the default baseline from; name one with --base=REV"
  base=$(git -C "$repo" merge-base HEAD origin/main) \
    || die "HEAD and origin/main have no merge-base; name the baseline with --base=REV"
fi
base=$(git -C "$repo" rev-parse --verify --quiet "$base^{commit}") || die "$chosen is not a commit"

read -r -a cargo <<< "${CARGO:-cargo +nightly}"
"${cargo[@]}" --version > /dev/null 2>&1 \
  || die "cannot run \"${cargo[*]}\"; set CARGO to the cargo command to use"

if command -v sha256sum >/dev/null; then sha() { sha256sum "$1" | cut -d' ' -f1; }
else sha() { shasum -a 256 "$1" | cut -d' ' -f1; }; fi

has_hook() { grep -q ROKOKO_PROOF_OUT "$1/$hook_file" 2>/dev/null; }
has_hook "$repo" \
  || die "the working tree lacks the ROKOKO_PROOF_OUT hook in $hook_file (scripts/proof-hash.patch)"

mkdir -p "$dir" || die "cannot create --dir=$dir"
dir=$(cd "$dir" && pwd) || die "cannot enter --dir=$dir"
worktree=$dir/baseline
git -C "$repo" worktree remove --force "$worktree" 2>/dev/null || rm -rf "$worktree" \
  || die "cannot remove the previous $worktree"
git -C "$repo" worktree prune || die "git worktree prune failed"
cleanup() { git -C "$repo" worktree remove --force "$worktree" 2>/dev/null || true; }
trap cleanup EXIT
git -C "$repo" worktree add --quiet --detach "$worktree" "$base" \
  || die "cannot check out the baseline $base in $worktree"
# A baseline that already carries the hook (the patch was merged) is used as is.
if has_hook "$worktree"; then
  patched=no
else
  patched=yes
  [ -f "$patch" ] || die "the baseline $base lacks the hook and there is no $patch to add it"
  git -C "$worktree" apply "$patch" \
    || die "scripts/proof-hash.patch does not apply to the baseline $base, which lacks the hook"
fi
subject() { git -C "$repo" log -1 --format='%h %s' "$1"; }
if [ "$patched" = yes ]; then
  echo "baseline: $(subject "$base") ($chosen; + proof-hash.patch)"
else
  echo "baseline: $(subject "$base") ($chosen; it already has the hook)"
fi
echo "working tree: $(subject HEAD) (+ uncommitted changes)"
if [ "$patched" = yes ]; then
  echo "proof-hash.patch only touches: $(git -C "$worktree" diff --name-only | tr '\n' ' ')"
fi
# Builds with different features do not share a target directory.
suffix=''
if [ -n "$features" ]; then
  echo "features: $features"
  suffix=-${features//[^A-Za-z0-9_.-]/+}
fi

status=0
results=$dir/results.txt
: > "$results" || die "cannot write $results"
for ring in ${rings//,/ }; do
  stem=$(basename "$ring" .toml)
  for side in baseline head; do
    if [ "$side" = baseline ]; then src=$worktree; else src=$repo; fi
    [ -f "$src/$ring" ] || die "$side has no $ring"
    target=$dir/target-$side-$stem$suffix
    log=$dir/build-$side-$stem.log
    echo "building $side for $ring"
    (cd "$src" && ROKOKO_RING=$ring "${cargo[@]}" build --release \
      ${features:+--features "$features"} --target-dir "$target") > "$log" 2>&1 \
      || die "the $side build (${cargo[*]} build) failed for $ring; see $log"
    for set in ${sets//,/ }; do
      for run in $(seq "$runs"); do
        out=$dir/$side-$stem-$set-$run
        # No proof left from an earlier invocation can stand in for this run's.
        rm -f "$out.bin" || die "cannot remove $out.bin"
        start=$(date +%s)
        (cd "$src" && ROKOKO_PROOF_OUT=$out.bin "$target/release/rokoko" "$set" > "$out.log" 2>&1) \
          || die "$side $ring $set run $run failed; see $out.log"
        [ -s "$out.bin" ] || die "$side $ring $set run $run wrote no proof to $out.bin; see $out.log"
        seconds=$(( $(date +%s) - start ))
        size=$(grep -o 'Wire proof size: [0-9.]* KB' "$out.log" | grep -o '[0-9.]* KB' || true)
        echo "$stem $set $side $run $(sha "$out.bin") $(wc -c < "$out.bin" | tr -d ' ') ${seconds}s $size" \
          | tee -a "$results" || die "cannot write $results"
      done
    done
  done
done

echo
printf '%-10s %-5s %-17s %-17s %-6s %s\n' ring set 'baseline sha256' 'head sha256' match runs
for ring in ${rings//,/ }; do
  stem=$(basename "$ring" .toml)
  for set in ${sets//,/ }; do
    # One hash per side when its runs agree, else "differs between runs".
    side_hash() {
      awk -v r="$stem" -v s="$set" -v d="$1" '$1 == r && $2 == s && $3 == d { print $5 }' "$results" \
        | sort -u | awk '{ h = $0; n++ } END { print (n == 1 ? substr(h, 1, 16) : "nondeterministic") }'
    }
    b=$(side_hash baseline) h=$(side_hash head)
    if [ "$b" = "$h" ] && [ "$b" != nondeterministic ]; then verdict=yes; else verdict=NO; status=1; fi
    printf '%-10s %-5s %-17s %-17s %-6s %s\n' "$stem" "$set" "$b" "$h" "$verdict" "$runs+$runs"
  done
done
echo "full hashes, sizes and run times: $results"
exit $status
