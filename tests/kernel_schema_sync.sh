#!/bin/sh
# kernel_schema_sync.sh -- every kernel library this build produced declares each op it shares
# with another library with one schema.
#
#     tests/kernel_schema_sync.sh build/bin/rad-schemas build/radiance_home/kernels/*.so
#
# Op schemas are written out by hand in each kernel library (libref, libavx, libr4d, libr3d,
# libhalo, and the plugins beside them), and the loader's schema_same refuses a whole library at
# the first op whose schema differs from the one already registered. It names one op a run, and a
# library this host does not load is never checked at all, so a parameter added to three copies
# and forgotten in two only shows when an image that builds every library loads them together.
# rad-schemas diffs them all at once (parameter keys, kinds and requiredness; operand roles and
# optionality), and exits 1 listing every op that disagrees.
#
# Libraries a build does not produce (libr3d and libhalo need gfx11 targets, libr4d gfx12) are left
# out by the caller; exit 77 (ctest's SKIP_RETURN_CODE) when fewer than two remain.
set -e
[ $# -ge 1 ] || { echo "usage: $0 <rad-schemas> <plugin.so>..." >&2; exit 2; }
schemas=$1; shift
[ -x "$schemas" ] || { echo "  SKIP no rad-schemas at $schemas"; exit 77; }
for so in "$@"; do
    [ -r "$so" ] || { echo "kernel library $so was configured but is not there" >&2; exit 1; }
done
[ $# -ge 2 ] || { echo "  SKIP fewer than two kernel libraries to compare"; exit 77; }
echo "comparing the op schemas of: $*"
exec "$schemas" "$@"
