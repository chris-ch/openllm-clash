#!/usr/bin/env bash
# Pack the folder for the board into one file for testers, with the licences and the guide. See `make board-download`.
#
#   tools/package-download.sh <folder from package-board.sh> <output folder>
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
folder=$1 out=$2
version=$(git describe --always --dirty --exclude '*')
if [[ $version == *-dirty ]]; then echo "warning: there are changes that are not committed, the version is $version" >&2; fi
echo "$version" >"$folder/VERSION"
rm -f "$folder/packages/.lock"

cp doc/board-testers.md "$folder/README.md"
cp LICENSE "$folder/LICENSE"
cp data/qwen3-1.7b/LICENSE "$folder/LICENSE-Qwen3"
cat >"$folder/NOTICE" <<'END'
OpenLLM Clash, https://github.com/chris-ch/openllm-clash: MIT licence, see LICENSE.

data/ contains Qwen3-1.7B by the Qwen team, https://huggingface.co/Qwen/Qwen3-1.7B: Apache License 2.0, see LICENSE-Qwen3.
The model was changed: data/image/model.bin has its weights rounded to 4 bits and arranged for this chip. The other files
in data/qwen3-1.7b are unchanged. This project is not affiliated with or endorsed by the Qwen team.

packages/ contains unchanged Python packages with their own licences: tokenizers (Apache License 2.0, same text as
LICENSE-Qwen3), Jinja2 and MarkupSafe (BSD-3-Clause).
END

mkdir -p "$out"
file=openllm-kria-$version.tar.gz
rm -f "$out"/openllm-kria-*
# Without the name of the user who packed it.
tar --create --owner=0 --group=0 --numeric-owner --sort=name -C "$(dirname "$folder")" "$(basename "$folder")" | gzip -1 >"$out/$file"
(cd "$out" && sha256sum "$file" | tee "$file.sha256")
ls -lh "$out"
