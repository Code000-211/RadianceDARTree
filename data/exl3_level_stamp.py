#!/usr/bin/env python3
"""exl3_level_stamp.py -- write an exllamav3 level's stamp.json so exl3quant's codebook check bites.

exllamav3's output level carries no stamp.json: the exl3i reader takes codebook=mad from the recipe and
cannot tell a level of another codebook from noise (plugin/exl3quant/exl3_quant.cpp:269-303, stamp_agrees
returns true when the directory has no stamp). This writes the smallest stamp the reader accepts for
exl3i's mad, the ourq form -- the last run's args must name codebook "mad" and the constants exl3i's
(plugin/exl3import/common/exl3i_decode.h:31-33: EXL3I_MAD_A 0xD0474B, EXL3I_MAD_B 0x2545F491) -- so a
level stamped otherwise is refused with the stamp's own numbers instead of read. Standard library only,
CPU only; run it with `python3 -I`.
"""
import json
import os
import sys

MAD_A = 0xD0474B
MAD_B = 0x2545F491


def agrees(stamp):
    """True when `stamp` is a list whose last run names codebook mad at exl3i's constants."""
    if not isinstance(stamp, list) or not stamp or not isinstance(stamp[-1], dict):
        return False
    args = stamp[-1].get("args")
    return isinstance(args, dict) and args.get("codebook") == "mad" \
        and args.get("mad_a") == MAD_A and args.get("mad_b") == MAD_B


def main(argv):
    if len(argv) != 2 or not os.path.isdir(argv[1]):
        sys.exit("usage: exl3_level_stamp.py <exllamav3 level directory>")
    path = os.path.join(argv[1], "stamp.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                if agrees(json.load(f)):
                    print("exl3_level_stamp: %s already carries the mad stamp" % path)
                    return 0
        except (OSError, ValueError):
            pass
        sys.exit("refusing to overwrite %s: edit it by hand if it is not the stamp another tool wrote"
                 % path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{"stamp": "exl3i-mad", "args": {"codebook": "mad", "mad_a": MAD_A, "mad_b": MAD_B}}], f)
        f.write("\n")
    print("exl3_level_stamp: wrote %s (codebook mad, a = %d, b = %d, exl3i's)" % (path, MAD_A, MAD_B))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
