#!/usr/bin/env python3
"""exl3_recipe_check.py -- a name check for an exl3 recipe against a level directory and a checkpoint.

Reads the level's and the checkpoint's model.safetensors.index.json, expands each recipe line's pattern to the
source names the code reads, and prints per recipe line how many tensors it takes, then every tensor nothing
takes. It is a checker, not a converter: CPU only, standard library only; run it with `python3 -I`.

Which file a line reads and by which name:
- exl3i lines (with src=) read the level, through the rule of PR #9 / #19 / #32: a container weight goes to
  model.language_model.layers.<L>[.mlp.experts.<E>], or to the head's scope at the virtual layer L = n_layers
  (mtp.layers.0[.mlp.experts.<E>], plugin/exl3quant/exl3_quant.cpp:152-186), plus its projection names
  (kDense :77-92, the expert arms), mtp.fc at the head's root, lm_head for the head row, and takes each
  projection's trellis (:385-403) with its suh and svh planes (:494-504).
- rtn / cast lines (no src=) read the checkpoint, through the arch's maps: the embeddings and the final norm
  (plugin/qwen35_exl3/qwen35_exl3.cpp:833-837), the attention layers' src fields :956-963, the GDN layers'
  :967-975, a / b :627-629, the router :1004, the shared expert and its gate :1005-1009 (the block's maps:
  rad_block_moe_fp8.h:780, :922, :1593-1619, :1656, rad_block_gdn_exl3.h:119-132), and the head's root
  singles on their own mtp.* names.

Expected to be taken by nothing: the vision tower's tensors (out by name), the checkpoint's bf16 originals
of every weight the level serves, and the level's own tensors the recipe takes from the checkpoint instead
(its shared expert, router, embeddings, and the MTP head's bf16 / f16 singles).
"""
import fnmatch
import json
import os
import re
import sys

PRE = "model.language_model.layers"

# an exl3i line's container stem -> the level's projection names it reads (exl3_quant.cpp kDense :77-92,
# the expert arms; the layer prefixes :152-186). Each projection carries .trellis, .suh and .svh. The
# attention stems also read the MTP head's layer (the virtual layer = n_layers, mtp.layers.0); the GDN
# stems do not -- the head has no GDN row (its feed-forward is routed).
EXL3_STEMS = {
    "attn_qg":     ["self_attn.q_proj"],
    "attn_k":      ["self_attn.k_proj"],
    "attn_v":      ["self_attn.v_proj"],
    "attn_output": ["self_attn.o_proj"],
    "ssm_qkv":     ["linear_attn.in_proj_qkv"],
    "ssm_z":       ["linear_attn.in_proj_z"],
    "ssm_out":     ["linear_attn.out_proj"],
    "ssm_ab":      ["linear_attn.in_proj_ab"],
}
EXL3_STEMS_MTP = ("attn_qg", "attn_k", "attn_v", "attn_output")
# the expert stems: the per-expert arm's projections, gate and up separate (each expert of every layer).
EXL3_EXPERTS = {
    "ffn_gate_up_exps": ["mlp.experts.*.gate_proj", "mlp.experts.*.up_proj"],
    "ffn_down_exps":    ["mlp.experts.*.down_proj"],
}
# a rtn / cast line's container name -> the checkpoint names it reads (the arch's maps, above).
CKPT_MAP = {
    "token_embd.weight":         ["model.language_model.embed_tokens.weight"],
    "output_norm.weight":        ["model.language_model.norm.weight"],
    "attn_norm.weight":          [PRE + ".*.input_layernorm.weight"],
    "ffn_norm.weight":           [PRE + ".*.post_attention_layernorm.weight"],
    "ssm_norm.weight":           [PRE + ".*.linear_attn.norm.weight"],
    "attn_q_norm.weight":        [PRE + ".*.self_attn.q_norm.weight"],
    "attn_k_norm.weight":        [PRE + ".*.self_attn.k_norm.weight"],
    "ssm_conv1d.weight":         [PRE + ".*.linear_attn.conv1d.weight"],
    "ssm_a_log":                 [PRE + ".*.linear_attn.A_log"],
    "ssm_dt.bias":               [PRE + ".*.linear_attn.dt_bias"],
    "ssm_a.weight":              [PRE + ".*.linear_attn.in_proj_a.weight"],
    "ssm_b.weight":              [PRE + ".*.linear_attn.in_proj_b.weight"],
    "ffn_gate_inp.weight":       [PRE + ".*.mlp.gate.weight"],
    "ffn_gate_up_shexp.weight":  [PRE + ".*.mlp.shared_expert.gate_proj.weight",
                                  PRE + ".*.mlp.shared_expert.up_proj.weight"],
    "ffn_down_shexp.weight":     [PRE + ".*.mlp.shared_expert.down_proj.weight"],
    "ffn_gate_shexp.weight":     [PRE + ".*.mlp.shared_expert_gate.weight"],
}

# the MTP head's checkpoint twins: the virtual layer's rows also read the head's scope, and its root
# singles take their own container names.
CKPT_MAP_MTP = {
    "attn_norm.weight":          ["mtp.layers.0.input_layernorm.weight"],
    "ffn_norm.weight":           ["mtp.layers.0.post_attention_layernorm.weight"],
    "attn_q_norm.weight":        ["mtp.layers.0.self_attn.q_norm.weight"],
    "attn_k_norm.weight":        ["mtp.layers.0.self_attn.k_norm.weight"],
    "ffn_gate_inp.weight":       ["mtp.layers.0.mlp.gate.weight"],
    "ffn_gate_up_shexp.weight":  ["mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                                  "mtp.layers.0.mlp.shared_expert.up_proj.weight"],
    "ffn_down_shexp.weight":     ["mtp.layers.0.mlp.shared_expert.down_proj.weight"],
    "ffn_gate_shexp.weight":     ["mtp.layers.0.mlp.shared_expert_gate.weight"],
    "mtp.norm.weight":           ["mtp.norm.weight"],
    "mtp.pre_fc_norm_hidden.weight":    ["mtp.pre_fc_norm_hidden.weight"],
    "mtp.pre_fc_norm_embedding.weight": ["mtp.pre_fc_norm_embedding.weight"],
}

ROLES = (".trellis", ".suh", ".svh")


def read_names(directory, why):
    path = os.path.join(directory, "model.safetensors.index.json")
    try:
        with open(path, encoding="utf-8") as f:
            index = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit("cannot read %s (%s): %s" % (path, why, e))
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        sys.exit("%s: no weight_map (%s)" % (path, why))
    return sorted(index["weight_map"])


def parse_recipe(path):
    lines = []
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        sys.exit("cannot read the recipe: %s" % e)
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 2:
            sys.exit("%s:%d: not a rule (pattern quantizer [key=value ...]): %r" % (path, no, raw))
        opts = {}
        for o in fields[2:]:
            if "=" not in o:
                sys.exit("%s:%d: the option %r has no =" % (path, no, o))
            key, value = o.split("=", 1)
            opts[key] = value
        lines.append((no, fields[0], fields[1], opts))
    if not lines:
        sys.exit("%s: no rules" % path)
    return lines


def exl3_globs(pattern):
    """The level's tensor-name globs an exl3i line reads: one container weight -> its projections' planes.
    The MTP head too: the experts' and the attention wildcards also cover the head's layer
    (mtp.layers.0), the head's fused fc reads mtp.fc, and the head row reads lm_head."""
    def roles(base):
        return [base + r for r in ROLES]

    m = re.fullmatch(r"blk\.\*\.ffn_(gate_up|down)_exps\.\*\.weight", pattern)
    if m:
        projs = EXL3_EXPERTS["ffn_%s_exps" % m.group(1)]
        globs = [g for p in projs for g in roles(PRE + ".*." + p)]
        globs += [g for p in projs for g in roles("mtp.layers.0." + p)]
        return globs
    m = re.fullmatch(r"blk\.\*\.([a-z_0-9]+)\.weight", pattern)
    if m and m.group(1) in EXL3_STEMS:
        stem = m.group(1)
        globs = [g for p in EXL3_STEMS[stem] for g in roles(PRE + ".*." + p)]
        if stem in EXL3_STEMS_MTP:
            globs += [g for p in EXL3_STEMS[stem] for g in roles("mtp.layers.0." + p)]
        return globs
    if pattern == "mtp.fc.weight":
        return roles("mtp.fc")
    if pattern == "output.weight":
        return roles("lm_head")
    sys.exit("the exl3i pattern %r is not one the mapping knows" % pattern)


def ckpt_globs(pattern):
    """The checkpoint's tensor names a rtn / cast line reads (the arch's maps). The MTP head:
    the wildcard rows also read the head's scope, and the head's root singles their own mtp.* names."""
    def both(stem):
        globs = list(CKPT_MAP[stem])
        if stem in CKPT_MAP_MTP:
            globs += CKPT_MAP_MTP[stem]
        return globs

    if pattern in CKPT_MAP:
        return both(pattern)
    if pattern in CKPT_MAP_MTP:
        return list(CKPT_MAP_MTP[pattern])
    m = re.fullmatch(r"blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP:
        return both(m.group(1))
    sys.exit("the pattern %r is not one the mapping knows (rtn / cast read the checkpoint)" % pattern)


def main(argv):
    recipe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugin", "exl3quant",
                          "recipes", "ornith-15-35b-a3b-exl3-k4.recipe")
    rest = list(argv[1:])
    while rest and rest[0] == "--recipe":
        if len(rest) < 2:
            sys.exit("--recipe needs a path")
        recipe, rest = rest[1], rest[2:]
    if len(rest) != 2:
        sys.exit("usage: exl3_recipe_check.py [--recipe <recipe>] <level directory> <checkpoint directory>")
    level, ckpt = rest
    level_names = read_names(level, "the level")
    ckpt_names = read_names(ckpt, "the checkpoint")
    rules = parse_recipe(recipe)
    taken_level, taken_ckpt = {}, {}
    print("recipe:     %s" % recipe)
    print("level:      %s (%d tensors)" % (level, len(level_names)))
    print("checkpoint: %s (%d tensors)" % (ckpt, len(ckpt_names)))
    for no, pattern, quant, opts in rules:
        if quant == "exl3i":
            if "src" not in opts:
                sys.exit("%s:%d: an exl3i rule needs src=" % (recipe, no))
            globs, names, taken, which = exl3_globs(pattern), level_names, taken_level, "level"
        elif quant in ("rtn", "cast"):
            globs, names, taken, which = ckpt_globs(pattern), ckpt_names, taken_ckpt, "checkpoint"
        else:
            print("%s:%d: SKIP %s: quantiser %s is not mapped here" % (recipe, no, pattern, quant))
            continue
        count = 0
        for g in globs:
            for n in names:
                if n not in taken and fnmatch.fnmatchcase(n, g):
                    taken[n] = no
                    count += 1
        print("%d: %-33s %-6s -> %3d tensor(s) from the %s" % (no, pattern, quant, count, which))
    for label, names, taken in (("the level", level_names, taken_level),
                                ("the checkpoint", ckpt_names, taken_ckpt)):
        rest_n = [n for n in names if n not in taken]
        print("\nnothing takes %d of %s's tensors:" % (len(rest_n), label))
        for n in rest_n:
            print("  %s" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
