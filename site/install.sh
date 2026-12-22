#!/bin/sh
# LibreDub installer
#
#   curl -fsSL https://hectorrguez.github.io/libredub/install.sh | sh
#
# LibreDub's GPU stack ships as a Docker image, so "installing" means two things:
# pulling that image, and putting a small `libredub` launcher on your PATH that runs it
# with the right mounts. Nothing is installed system-wide and no sudo is used.
#
# Environment overrides:
#   LIBREDUB_IMAGE      image to run        (default ghcr.io/hectorrguez/dubsync-studio:latest)
#   LIBREDUB_BIN_DIR    where the launcher goes (default ~/.local/bin)
#   LIBREDUB_SKIP_PULL  set to 1 to skip `docker pull` (the first run pulls instead)
set -eu

# Everything runs from main(), called on the last line, so a download cut off halfway
# cannot execute a partial script.
main() {
  # The image still publishes under the repository's old name; switch this default to
  # ghcr.io/hectorrguez/libredub:latest once the first build under the new name exists.
  image="${LIBREDUB_IMAGE:-ghcr.io/hectorrguez/dubsync-studio:latest}"
  bin_dir="${LIBREDUB_BIN_DIR:-$HOME/.local/bin}"
  launcher="$bin_dir/libredub"

  say() { printf '%s\n' "$*"; }
  warn() { printf 'warning: %s\n' "$*" >&2; }
  die() { printf 'error: %s\n' "$*" >&2; exit 1; }

  [ "$(uname -s)" = "Linux" ] || die "LibreDub needs Linux (or WSL 2) with an NVIDIA GPU."
  command -v docker >/dev/null 2>&1 || die "Docker is not installed. See https://docs.docker.com/engine/install/ and run this again."

  if ! docker info >/dev/null 2>&1; then
    warn "Docker is installed but this user cannot reach it. Start Docker, or add yourself to the docker group."
  elif ! docker info 2>/dev/null | grep -qi nvidia; then
    warn "Docker has no NVIDIA runtime. Install the NVIDIA Container Toolkit before your first run:"
    warn "  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
  fi

  mkdir -p "$bin_dir"
  write_launcher "$launcher" "$image"
  chmod 755 "$launcher"
  say "Installed $launcher"

  if [ "${LIBREDUB_SKIP_PULL:-0}" = "1" ]; then
    say "Skipped the image download. The first run will pull $image."
  else
    say "Pulling $image (large, one time)..."
    docker pull "$image" || warn "Could not pull the image now. The first run will try again."
  fi

  case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *) say ""
       say "$bin_dir is not on your PATH. Add this to your shell profile:"
       say "  export PATH=\"$bin_dir:\$PATH\"" ;;
  esac

  say ""
  say "Next:"
  say "  export OPENROUTER_API_KEY=sk-or-...    # or any OpenAI-compatible endpoint (Vertex AI also works)"
  say "  libredub film.mp4 --src en --tgt es"
}

# The launcher is written with a quoted heredoc so nothing in it is expanded at install
# time, except the image name, which is substituted on the one marked line.
write_launcher() {
  cat > "$1" <<'LAUNCHER'
#!/usr/bin/env bash
# libredub: runs the LibreDub Docker image against the current folder.
# Written by install.sh. Re-run the installer to update this file.
set -euo pipefail

IMAGE="${LIBREDUB_IMAGE:-__LIBREDUB_IMAGE__}"
MODELS="${LIBREDUB_MODELS:-$HOME/.cache/libredub/models}"

if [[ "${1:-}" == "self-update" ]]; then
  exec docker pull "$IMAGE"
fi

mkdir -p "$MODELS"

# The current folder is mounted at the same path inside the container and used as the
# working directory, so relative paths and the default outputs/ folder behave as if
# libredub ran natively. Weights are cached once per user, not per folder.
args=(run --rm --gpus all -v "$PWD:$PWD" -w "$PWD" -v "$MODELS:/models")
[[ -t 0 && -t 1 ]] && args+=(-it)

# Any argument that names an existing file or folder outside the current folder gets its
# parent mounted at the same path, so absolute paths keep working.
for a in "$@"; do
  [[ "$a" == -* || ! -e "$a" ]] && continue
  dir="$(cd "$(dirname "$a")" && pwd -P)"
  [[ "$dir/" == "$PWD/"* ]] || args+=(-v "$dir:$dir")
done

# Pass OpenRouter / OpenAI-compatible API settings (and optional Vertex AI credentials if present).
for v in \
  OPENROUTER_API_KEY \
  OPENAI_API_KEY \
  OPENAI_BASE_URL \
  LIBREDUB_LLM_BASE_URL \
  LIBREDUB_LLM_API_KEY \
  LIBREDUB_LLM_MODEL \
  LIBREDUB_ANCHOR_MODEL \
  LIBREDUB_TTS_BASE_URL \
  LIBREDUB_TTS_API_KEY \
  LIBREDUB_TTS_MODEL \
  VERTEX_ACCESS_TOKEN \
  LIBREDUB_WORKER_URL \
  LIBREDUB_WORKER_TOKEN; do
  [[ -n "${!v:-}" ]] && args+=(-e "$v")
done

if [[ -d "$HOME/.config/gcloud" ]]; then
  args+=(-v "$HOME/.config/gcloud:/root/.config/gcloud:ro")
fi
project="${GOOGLE_CLOUD_PROJECT:-}"
if [[ -z "$project" && -z "${OPENROUTER_API_KEY:-}" && -z "${LIBREDUB_LLM_BASE_URL:-}" && -z "${OPENAI_API_KEY:-}" ]] && command -v gcloud >/dev/null 2>&1; then
  project="$(gcloud config get-value project 2>/dev/null || true)"
fi
[[ -n "$project" ]] && args+=(-e "GOOGLE_CLOUD_PROJECT=$project")

exec docker "${args[@]}" "$IMAGE" libredub "$@"
LAUNCHER
  # Substitute the image name chosen at install time (| is safe: image names cannot contain it).
  tmp="$1.tmp"
  sed "s|__LIBREDUB_IMAGE__|$2|" "$1" > "$tmp" && mv "$tmp" "$1"
}

main "$@"
