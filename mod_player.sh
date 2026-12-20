#!/bin/bash
# mod_player.sh SONG.mod [options]: runs the player with the package's Python (.venv from install.sh, else python3 on PATH).
# The files of a build go to output/<SONG name>/ in the folder you run it from (MOD2GLSL_OUT=/some/folder puts them in
# /some/folder/<SONG name>/ instead); the script prints that folder at the end. --help lists every option.
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/.venv/bin/python3"
[ -x "$PY" ] || PY=python3
args=()
song=""
first=""
for a in "$@"; do
    if [ -f "$a" ]; then
        case "$a" in
            /*) ;;
            *) a="$PWD/$a" ;;                     # absolute: the player runs from the output folder
        esac
        [ -n "$first" ] || first="$a"
        if [ -z "$song" ]; then
            case "$(printf '%s' "${a##*.}" | tr 'A-Z' 'a-z')" in
                symmod|med|mmd0|mmd1|mmd2|mmd3|mmdc|it|mptm|xm|s3m|stm|mtm|mod|m15|nst|wow) song="$a" ;;   # the formats mod_player.py reads (v2.1)
            esac
        fi
    fi
    args+=("$a")
done
song="${song:-$first}"
if [ -z "$song" ]; then                           # no song given (--help, the --viz list): run here
    exec "$PY" "$HERE/mod2glsl/mod_player.py" "$@"
fi
name="$(basename "$song")"
OUT="${MOD2GLSL_OUT:-$PWD/output}/${name%.*}"
mkdir -p "$OUT" || exit 1
cd "$OUT" || exit 1
"$PY" "$HERE/mod2glsl/mod_player.py" "${args[@]}"
rc=$?
echo "mod_player.sh: the files of this build are in $OUT"
exit $rc
