#!/usr/bin/env bash
# Run from the repository root after entering the Nix shell.
set -euo pipefail

root=$PWD
dir="$root/docs/verification/lfs-guard/artifacts"
mkdir -p "$dir"
run=$(mktemp -d "$dir/run.XXXXXX")
exec > >(tee "$run/result.log") 2>&1
echo "nix develop --command bash quartz/scripts/lfs-guard.e2e.sh $*"
git --version
git lfs version
echo "fixture: $run"
if [[ -n ${1:-} ]]; then
  git show "$1:.gitattributes" > "$run/attributes"
else
  cp .gitattributes "$run/attributes"
  hook=$(git config --local --get hook.garden-lfs.command)
fi

# The only remote and LFS store are inside this disposable fixture.
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0
cd "$run"
git init -q --bare -b main remote.git
git init -q -b main source
cd source
git config user.name Fixture
git config user.email fixture@example.invalid
git lfs install --local
git remote add origin "$run/remote.git"
cp ../attributes .gitattributes
if [[ -n ${hook:-} ]]; then
  mkdir -p quartz/scripts
  cp "$root/quartz/scripts/pre-push-lfs.mjs" quartz/scripts/
  git config hook.garden-lfs.command "$hook"
  git config hook.garden-lfs.event pre-push
fi
git add .gitattributes
git commit -qm base
git push -q origin main
base=$(git rev-parse HEAD)

refuse() {
  if git push -q origin "$@" > "$run/push.log" 2>&1; then
    echo "FAIL: accepted $*"
    exit 1
  fi
  grep -F 'pre-push: ' "$run/push.log"
}

# Bypass clean in the fixture to reproduce plaintext hidden behind a corrected tip.
private='content/posts/26/sub dir/new file.md'
blob=$(printf 'ordinary bytes\n' | git hash-object -w --stdin)
git update-index --add --cacheinfo 100644 "$blob" "$private"
git commit -qm plaintext
git switch -q -c unsafe
git rm -q --cached -- "$private"
git commit -qm removed
git switch -q -c safe "$base"
refuse unsafe:main
refuse safe:ok unsafe:other
git merge -q -s ours --no-ff -m merged unsafe
refuse safe:merged
test "$(git --git-dir=../remote.git rev-parse main)" = "$base"
test -z "$(git --git-dir=../remote.git branch --list ok other merged)"
git switch -q -c selected "$base"

mkdir -p "content/posts/26/sub dir" content/posts/25 content/thoughts content/triathlon/wind/sample
printf 'hydrated\n' > "$private"
printf 'previous\n' > content/posts/25/previous.md
printf 'normal\n' > content/posts/public.md
printf 'notes\n' > 'content/thoughts/KV connector.md'
printf '{}\n' > content/triathlon/wind/sample/day.json
printf 'excluded\n' > unrelated.pdf
git add content unrelated.pdf
git commit -qm selected
git push -q origin selected:main selected:disposable
git push -q origin :disposable
git switch -q -c untrack
printf '\ncontent/posts/25/** -filter\n' >> .gitattributes
git add .gitattributes
git commit -qm untrack
refuse untrack:main

cd "$run"
GIT_LFS_SKIP_SMUDGE=1 git clone -q remote.git deploy
cd deploy
git lfs install --local
git config lfs.fetchexclude '*'
git config lfs.fetchinclude 'unrelated.pdf'
git lfs pointer --check --file="$private"
mkdir -p quartz/scripts
cp "$root/quartz/scripts/lfs-assets.mjs" quartz/scripts/
source "$root/deploy.sh"
prepare_lfs
for file in "$private" content/posts/25/previous.md 'content/thoughts/KV connector.md' content/triathlon/wind/sample/day.json; do
  cmp "$file" "../source/$file"
done
git lfs pointer --check --file=unrelated.pdf
test "$(git lfs ls-files --include=unrelated.pdf --json | node -p 'JSON.parse(require("fs").readFileSync(0)).files[0].downloaded')" = false
printf 'edited working copy\n' > "$private"
prepare_lfs
grep -qx 'edited working copy' "$private"

cd "$run"
git init -q --bare empty.git
GIT_LFS_SKIP_SMUDGE=1 git clone -q remote.git missing
cd missing
git config lfs.url "file://$run/empty.git"
mkdir -p quartz/scripts
cp "$root/quartz/scripts/lfs-assets.mjs" quartz/scripts/
if prepare_lfs > "$run/missing.log" 2>&1; then
  echo 'FAIL: accepted missing LFS objects'
  exit 1
fi
grep '"stage":"lfs-pull","state":"finished"' "$run/missing.log"
echo 'PASS: rejected plaintext history, lost filters and missing objects; hydrated only selected files'
