#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
chmod +x "$ROOT/bin/per_opt"
mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT/bin/per_opt" "$HOME/.local/bin/per_opt"
echo "Installed per_opt -> $HOME/.local/bin/per_opt"
case ":$PATH:" in
  *":$HOME/.local/bin:"*) ;;
  *)
    echo "Note: add ~/.local/bin to your PATH:"
    echo '  export PATH="$HOME/.local/bin:$PATH"'
    ;;
esac
