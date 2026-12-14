# Source this file from the repository. AME_TOOLCHAIN_ROOT overrides the installation directory.
_ame_select_toolchain() {
    local project base values
    project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || return
    base=${AME_TOOLCHAIN_ROOT:-"$project/../toolchains/ame-ztt-v06"}
    if (( $# > 1 )); then
        printf '%s\n' 'Usage: source env.sh [latest|version|registered-toolchain-id]' >&2
        return 2
    fi
    if [[ ! -d "$base" ]]; then
        printf 'Toolchain directory not found: %s\nSet AME_TOOLCHAIN_ROOT to your installation directory.\n' "$base" >&2
        return 2
    fi
    base=$(cd -- "$base" && pwd -P) || return
    values=$(python3 -I -B - "$project" "$base" "${1-latest}" <<'PYCODE'
import os
import sys
from pathlib import Path

project, base = map(Path, sys.argv[1:3])
sys.path.insert(0, str(project))
from suite.toolchains import environment, paths, resolve

try:
    lock = resolve(project, sys.argv[3])
    values = environment(lock, project, base, os.environ)
    required = set(paths(lock, project, base)) | {'PATH'}
    if not required <= values.keys() or any(not values[key] for key in required):
        raise ValueError('Incomplete toolchain environment')
    for name, value in values.items():
        if '\n' in value or '\r' in value:
            raise ValueError('Invalid environment value: ' + name)
        print(name + '=' + value)
except (ValueError, OSError, KeyError, TypeError) as exc:
    sys.exit(str(exc))
PYCODE
    ) || return
    local -a entries
    mapfile -t entries <<< "$values"
    export "${entries[@]}"
    hash -r
    printf 'Toolchain: %s (%s)\n' "$AME_TOOLCHAIN" "$BUDDY_BIN"
}
if _ame_select_toolchain "$@"; then
    unset -f _ame_select_toolchain
else
    unset -f _ame_select_toolchain
    return 2
fi
