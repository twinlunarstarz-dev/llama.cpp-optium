#!/usr/bin/env python3
"""Convert a Looped-Qwen4 recurrent-depth adapter checkpoint to a small GGUF sidecar.

The adapter is NOT merged into the base model GGUF. It is a ~100 MiB sidecar with the
per-core-layer weights plus the loop metadata that describes how the core is replayed.

Checkpoint layout (alesha v3)::

    workspace_entry.{entry_a,entry_b,g_mix_base,g_mix_pass,g_mix_rem,
                     g_state_base,g_state_pass,g_state_rem,norm_a.weight,norm_s.weight}
    core_steps.<i>.layer.<module>.{lora_a,lora_b,pass_delta,rem_delta}
    core_steps.<i>.mixer.{gamma,gamma_pass,gamma_rem,delta_kappa,dkappa_pass,
                          dkappa_rem,mix_a,mix_b,norm.weight}
    coda.<j>.<module>.{lora_a,lora_b}

Sidecar naming::

    loop.entry.<leaf>
    loop.blk.<phys>.<module>.<leaf>       # core_start <= phys < core_end
    loop.blk.<phys>.mixer.<leaf>          # mixer layers only
    loop.blk.<phys>.<module>.lora_a|b     # coda_start <= phys < coda_start + coda_layers

"""

import argparse
import json
import os
import struct

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

DTYPE_TO_GGML = {"F32": GGML_TYPE_F32, "F16": GGML_TYPE_F16, "BF16": GGML_TYPE_BF16}
ALIGNMENT = 32


def align(n, a=ALIGNMENT):
    return (n + a - 1) // a * a


class Writer:
    def __init__(self, f):
        self.f = f

    def u32(self, v):
        self.f.write(struct.pack("<I", v))

    def u64(self, v):
        self.f.write(struct.pack("<Q", v))

    def f32(self, v):
        self.f.write(struct.pack("<f", v))

    def string(self, s):
        b = s.encode("utf-8")
        self.u64(len(b))
        self.f.write(b)

    def kv(self, key, value):
        self.string(key)
        if isinstance(value, bool):
            self.u32(GGUF_TYPE_BOOL)
            self.f.write(struct.pack("<B", 1 if value else 0))
        elif isinstance(value, int):
            self.u32(GGUF_TYPE_UINT32)
            self.u32(value)
        elif isinstance(value, float):
            self.u32(GGUF_TYPE_FLOAT32)
            self.f32(value)
        elif isinstance(value, str):
            self.u32(GGUF_TYPE_STRING)
            self.string(value)
        elif isinstance(value, (list, tuple)):
            self.u32(GGUF_TYPE_ARRAY)
            self.u32(GGUF_TYPE_UINT32)
            self.u64(len(value))
            for item in value:
                self.u32(int(item))
        else:
            raise TypeError("unsupported metadata value for %s: %s" % (key, type(value)))


def read_safetensors(path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len))
        data_start = 8 + hdr_len
        header.pop("__metadata__", None)
        out = {}
        for name, info in header.items():
            begin, end = info["data_offsets"]
            out[name] = {
                "shape": info["shape"],
                "dtype": info["dtype"],
                "offset": data_start + begin,
                "nbytes": end - begin,
                "dtype_size": 4 if info["dtype"] == "F32" else 2,
            }
    return out


def loop_meta(spec):
    lc = spec.get("loop_config", spec)
    return {
        "version": int(spec.get("version", 3)),
        "mode": str(lc.get("mode", "gated_workspace")),
        "core_start": int(lc.get("core_start", 12)),
        "core_end": int(lc.get("core_end", 28)),
        "num_passes": int(lc.get("num_passes", 3)),
        "max_passes": int(lc.get("max_passes", 8)),
        "max_trained_passes": int(lc.get("max_trained_passes", 3)),
        "hc_count": int(lc.get("hc_count", 4)),
        "hidden_size": int(lc.get("hidden_size", 2048)),
        "entry_rank": int(lc.get("entry_rank", 128)),
        "mixer_rank": int(lc.get("mixer_rank", 128)),
        "mixer_layers": [int(x) for x in lc.get("mixer_layers", [])],
        "mixer_source": str(lc.get("mixer_source", "core_exit")),
        "s_hat_mode": str(lc.get("s_hat_mode", "rms_match")),
        "delta_rms_match": bool(lc.get("delta_rms_match", False)),
        "per_pass_conditioning": bool(lc.get("per_pass_conditioning", True)),
        "lora_rank": int(lc.get("lora_rank", 16)),
        "lora_alpha": float(lc.get("lora_alpha", 32.0)),
        "coda_lora_rank": int(lc.get("coda_lora_rank", 16)),
        "coda_lora_layers": int(lc.get("coda_lora_layers", 8)),
        "loop_cd_omega": float(lc.get("loop_cd_omega", 0.0)),
        "loop_cd_ref": str(lc.get("loop_cd_ref", "first")),
        "loop_cd_rms_match": bool(lc.get("loop_cd_rms_match", True)),
        "loop_cd_rms_mode": str(lc.get("loop_cd_rms_mode", "per_stream")),
    }


def map_name(name, meta):
    cs = meta["core_start"]
    ce = meta["core_end"]
    n_coda = meta["coda_lora_layers"]

    if name.startswith("workspace_entry."):
        leaf = name[len("workspace_entry."):]
        if leaf.endswith(".weight"):
            leaf = leaf[: -len(".weight")]
        return "loop.entry." + leaf

    if name.startswith("core_steps."):
        parts = name.split(".")
        i = int(parts[1])
        phys = cs + i
        if not 0 <= i < ce - cs:
            raise ValueError("%s: core step %d outside the declared core" % (name, i))
        rest = ".".join(parts[2:])
        if rest.startswith("layer."):
            rest = rest[len("layer."):]
        return "loop.blk.%d.%s" % (phys, rest)

    if name.startswith("coda."):
        parts = name.split(".")
        j = int(parts[1])
        if not 0 <= j < n_coda:
            raise ValueError("%s: coda step %d outside 0..%d" % (name, j, n_coda - 1))
        return "loop.blk.%d.%s" % (ce + j, ".".join(parts[2:]))

    raise ValueError("unexpected tensor name: %s" % name)


def main():
    ap = argparse.ArgumentParser(description="convert a Looped-Qwen4 adapter checkpoint to GGUF")
    ap.add_argument("ckpt", help="ckpt_best_alesha_v3.safetensors")
    ap.add_argument("--output", "-o", required=True, help="output GGUF path")
    ap.add_argument("--spec", help="loop spec JSON (default: ckpt with a .json suffix)")
    args = ap.parse_args()

    spec_path = args.spec or os.path.splitext(args.ckpt)[0] + ".json"
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    meta = loop_meta(spec)
    cs, ce = meta["core_start"], meta["core_end"]

    tensors = read_safetensors(args.ckpt)

    rows = {}
    for name, info in tensors.items():
        new = map_name(name, meta)
        if new in rows:
            raise SystemExit("name collision: %s and %s both map to %s" % (rows[new][0], name, new))
        rows[new] = (name, info)

    for phys in range(cs, ce):
        if not any(n.startswith("loop.blk.%d." % phys) for n in rows):
            raise SystemExit("core layer %d has no tensors" % phys)
    for lid in meta["mixer_layers"]:
        if not any(n.startswith("loop.blk.%d.mixer." % lid) for n in rows):
            raise SystemExit("mixer layer %d has no tensors" % lid)
    if not any(n.startswith("loop.entry.") for n in rows):
        raise SystemExit("no workspace_entry tensors")

    ordered = sorted(rows.items())

    kv = [
        ("general.architecture", "qwen4exp"),
        ("general.type", "adapter"),
        ("loop.adapter.version", meta["version"]),
        ("loop.mode", meta["mode"]),
        ("loop.start", cs),
        ("loop.end", ce),
        ("loop.count", meta["num_passes"]),
        ("loop.max_passes", meta["max_passes"]),
        ("loop.max_trained_passes", meta["max_trained_passes"]),
        ("loop.hc_count", meta["hc_count"]),
        ("loop.hidden_size", meta["hidden_size"]),
        ("loop.entry_rank", meta["entry_rank"]),
        ("loop.mixer_rank", meta["mixer_rank"]),
        ("loop.mixer_layers", meta["mixer_layers"]),
        ("loop.mixer_source", meta["mixer_source"]),
        ("loop.s_hat_mode", meta["s_hat_mode"]),
        ("loop.delta_rms_match", meta["delta_rms_match"]),
        ("loop.per_pass_conditioning", meta["per_pass_conditioning"]),
        ("loop.lora_rank", meta["lora_rank"]),
        ("loop.lora_alpha", meta["lora_alpha"]),
        ("loop.coda_lora_rank", meta["coda_lora_rank"]),
        ("loop.coda_lora_layers", meta["coda_lora_layers"]),
        ("loop.loop_cd_omega", meta["loop_cd_omega"]),
        ("loop.loop_cd_ref", meta["loop_cd_ref"]),
        ("loop.loop_cd_rms_mode", meta["loop_cd_rms_mode"]),
        ("loop.tensor_count", len(ordered)),
        # the same three values under the arch key that llama.cpp reads for looped models
        ("qwen4exp.loop.start", cs),
        ("qwen4exp.loop.end", ce),
        ("qwen4exp.loop.count", meta["num_passes"]),
    ]

    offsets = []
    running = 0
    for _, (_, info) in ordered:
        offsets.append(running)
        running = align(running + info["nbytes"])

    with open(args.ckpt, "rb") as src, open(args.output, "wb") as dst:
        w = Writer(dst)
        w.u32(GGUF_MAGIC)
        w.u32(GGUF_VERSION)
        w.u64(len(ordered))
        w.u64(len(kv))
        for key, value in kv:
            w.kv(key, value)

        for (new, (_, info)), off in zip(ordered, offsets):
            w.string(new)
            w.u32(len(info["shape"]))
            for dim in reversed(info["shape"]):
                w.u64(int(dim))
            w.u32(DTYPE_TO_GGML[info["dtype"]])
            w.u64(off)

        data_start = align(dst.tell())
        dst.write(b"\0" * (data_start - dst.tell()))

        written = 0
        for (new, (orig, info)), off in zip(ordered, offsets):
            if off > written:
                dst.write(b"\0" * (off - written))
                written = off
            src.seek(info["offset"])
            remaining = info["nbytes"]
            while remaining:
                chunk = src.read(min(remaining, 1 << 24))
                if not chunk:
                    raise SystemExit("short read on %s" % orig)
                dst.write(chunk)
                remaining -= len(chunk)
            written += info["nbytes"]

    size = os.path.getsize(args.output)
    print("wrote %s" % args.output)
    print("  tensors      : %d" % len(ordered))
    print("  data         : %.2f MiB" % (running / 1048576.0))
    print("  file         : %.2f MiB" % (size / 1048576.0))
    print("  loop         : core [%d, %d), passes %d, mixer layers %s"
          % (cs, ce, meta["num_passes"], meta["mixer_layers"]))
    print("  first names  : %s" % ", ".join(n for n, _ in ordered[:4]))


if __name__ == "__main__":
    main()
