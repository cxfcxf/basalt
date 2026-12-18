"""Pack the Mistral 5 Nano Preview consolidated checkpoint for Basalt."""

import argparse
import base64
import itertools
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

import model_sections as sections
import tiktoken_tokenizer as bpe
import tokenizer
from model_file import Stream

ARCH = "mistral5"
MOE = (5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66)
DENSE = ("layers.", "mtp_", "norm.", "wide_residual_readout.", "tok_embeddings.", "output.")
SCALE = ".qscale_weight"
# matrices the engine reads as one: their rows follow each other in the pack, in this order
JOINED = (
    ("attention.wq", "attention.wk", "attention.wv", "attention.wo_gate", "attention.w_decay", "attention.w_beta"),
    ("gate", "routed_expert_down_proj"),
    ("attention.indexer.wk", "attention.indexer.weights_proj"),
)
PARTS = (
    ("w1.weight", [4096, 384]),
    ("w1.weight_scale", [4096, 24]),
    ("w2.weight", [768, 2048]),
    ("w2.weight_scale", [768, 128]),
)


def vocab(path):
    t = json.loads(path.read_bytes())
    names = [x["token_str"] for x in t["special_tokens"]]
    ranks = {base64.b64decode(x["token_bytes"]): x["rank"] for x in t["vocab"]}
    if len(names) != 1000 or len(ranks) != 261144 or list(ranks.values()) != list(range(len(ranks))):
        raise ValueError("unexpected Tekken vocabulary")
    tokens = names + [bpe.spell(x) for x in ranks]
    if len(set(tokens)) != len(tokens):
        raise ValueError("duplicate token")
    return {
        "general.architecture": ARCH,
        "general.name": "Mistral 5 Nano Preview",
        "mistral5.block_count": 40,
        "mistral5.embedding_length": 3072,
        "mistral5.expert_count": 512,
        "mistral5.expert_used_count": 10,
        "mistral5.expert_feed_forward_length": 4096,
        "mistral5.context_length": 1048576,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": [3] * 1000 + [1] * len(ranks),
        "tokenizer.ggml.merges": bpe.merges(ranks),
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": ARCH,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.chat_template": (
            "<s>{% if messages[0].role == 'system' %}[SYSTEM_PROMPT]{{ messages[0].content }}[/SYSTEM_PROMPT]{% endif %}"
            '[MODEL_SETTINGS]{"reasoning_effort": "{{ reasoning_effort | default(\'high\', true) }}"}[/MODEL_SETTINGS]'
            "{% for m in messages %}{% if m.role == 'user' %}[INST]{{ m.content }}[/INST]"
            "{% elif m.role == 'assistant' %}{{ m.content }}</s>{% endif %}{% endfor %}"
        ),
    }


class Shards:
    def __init__(self, source):
        self.index = {}
        for i in range(1, 5):
            p = source / f"consolidated-{i:05}-of-00004.safetensors"
            f = p.open("rb")
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 64 << 20:
                raise ValueError(f"invalid header {p}")
            for key, desc in json.loads(f.read(n)).items():
                if key == "__metadata__":
                    continue
                start, end = desc["data_offsets"]
                if key in self.index or not 0 <= start < end <= p.stat().st_size - n - 8:
                    raise ValueError(key)
                self.index[key] = (f, start + n + 8, end - start, desc["dtype"], desc["shape"])

    def chunks(self, key):
        f, offset, left, *_ = self.index[key]
        f.seek(offset)
        while left:
            data = f.read(min(left, 8 << 20))
            if not data:
                raise EOFError(key)
            left -= len(data)
            yield data

    def experts(self):
        for layer in [f"layers.{i}" for i in MOE] + ["mtp_layers.0"]:
            print(f"packing experts {layer}", flush=True)
            for e in range(512):
                for part, shape in PARTS:
                    k = f"{layer}.experts.{e}.{part}"
                    _, _, size, dtype, dims = self.index[k]
                    if dtype != "U8" or dims != shape or size != shape[0] * shape[1]:
                        raise ValueError(k)
                    yield from self.chunks(k)


    def array(self, key, dtype):
        return np.frombuffer(b"".join(self.chunks(key)), dtype)

    def fp8(self, key):
        """The E4M3 codes and E8M0 scales of a BF16 matrix on its 1x32 grid."""
        scale = self.array(key[: -len(".weight")] + SCALE, "<f4")
        bits = scale.view("<u4")
        if np.any(bits & 0x807FFFFF) or np.any(bits == 0):
            raise ValueError(f"{key}: a scale is not a power of two")
        words = self.array(key, "<u2").reshape(-1, 32)
        x = (words.astype("<u4") << 16).view("<f4") / scale[:, None]
        codes = E4M3[x.view("<u4") >> 16]
        return codes.tobytes(), (bits >> 23).astype(np.uint8).tobytes()


def vision_parts(s, cfg):
    """The image encoder's tensors under the names it reads: BF16 as released (q|k|v and gate|up joined), norms in F32."""
    ve = cfg["vision_encoder"]
    W, F = int(ve["hidden_size"]), int(ve["intermediate_size"])
    out = []

    def bf16(name, keys, shapes):
        for k, shape in zip(keys, shapes):
            if s.index[k][3] != "BF16" or s.index[k][4] != shape:
                raise ValueError(f"{k}: expected BF16 {shape}")
        size = sum(s.index[k][2] for k in keys)
        out.append((name, 30, Stream(size, itertools.chain.from_iterable(s.chunks(k) for k in keys))))

    def f32(name, key, n):
        if s.index[key][3] != "BF16" or s.index[key][4] != [n]:
            raise ValueError(f"{key}: expected BF16 [{n}]")
        out.append((name, 0, (s.array(key, "<u2").astype("<u4") << 16).tobytes()))

    ps, m = int(ve["patch_size"]), int(ve["spatial_merge_size"])
    bf16("v.patch_embd", ["vision_encoder.patch_conv.weight"], [[W, 3, ps, ps]])
    f32("v.ln_pre", "vision_encoder.ln_pre.weight", W)
    for i in range(int(ve["num_hidden_layers"])):
        p, b = f"vision_encoder.transformer.layers.{i}.", f"v.blk.{i}."
        f32(b + "attn_norm", p + "attention_norm.weight", W)
        f32(b + "ffn_norm", p + "ffn_norm.weight", W)
        bf16(b + "attn_qkv", [p + f"attention.w{x}.weight" for x in "qkv"], [[W, W]] * 3)
        bf16(b + "attn_out", [p + "attention.wo.weight"], [[W, W]])
        bf16(b + "ffn_gate_up", [p + "feed_forward.w1.weight", p + "feed_forward.w3.weight"], [[F, W]] * 2)
        bf16(b + "ffn_down", [p + "feed_forward.w2.weight"], [[W, F]])
    f32("v.pre_proj_norm", "pre_mm_projector_norm.weight", W)
    bf16("v.merger", ["patch_merger.merging_layer.weight"], [[W, W * m * m]])
    bf16("v.adapter_in", ["vision_language_adapter.w_in.weight"], [[cfg["dim"], W]])
    bf16("v.adapter_out", ["vision_language_adapter.w_out.weight"], [[cfg["dim"], cfg["dim"]]])
    return out


def e4m3_table():
    """The nearest E4M3 code (ties to even, saturating) of every BF16 value."""
    code = np.arange(127)
    exp, man = code >> 3, code & 7
    grid = np.where(exp == 0, man / 512.0, (1 + man / 8.0) * 2.0 ** (exp - 7.0))
    with np.errstate(invalid="ignore"):
        x = (np.arange(1 << 16, dtype="<u4") << 16).view("<f4").astype(np.float64)
    mag = np.minimum(np.abs(np.nan_to_num(x, nan=0.0, posinf=448.0, neginf=-448.0)), 448.0)
    hi = np.clip(np.searchsorted(grid, mag), 1, 126)
    lo = hi - 1
    up, down = grid[hi] - mag, mag - grid[lo]
    pick = np.where((up < down) | ((up == down) & (hi % 2 == 0)), hi, lo)
    return (pick | (np.signbit(x).astype(np.int64) << 7)).astype(np.uint8)


E4M3 = e4m3_table()


def dense_order(names):
    """The dense tensors in groups, the matrices of a joined group together."""
    left = dict.fromkeys(names)
    groups = []
    for k in names:
        for group in JOINED:
            if k.endswith("." + group[0] + ".weight") and k in left:
                stem = k[: -len(group[0] + ".weight")]
                run = [stem + g + ".weight" for g in group if stem + g + ".weight" in left]
                groups.append(run)
                for r in run:
                    del left[r]
    return groups + [[k] for k in left]


def pack(src, out):
    cfg = json.loads((src / "params.json").read_bytes())
    if (cfg["dim"], cfg["n_layers"], cfg["gdp"]["num_householder"], cfg["moe"]["expert_latent_dim"]) != (
        3072,
        72,
        3,
        768,
    ):
        raise ValueError("expected Nano Preview")
    quant = cfg["quantization"]
    if (quant["qformat_weight"], quant["block_size_in"], quant["block_size_out"]) != ("fp8_e4m3", 32, 1):
        raise ValueError("expected E4M3 projection scales with block size 1x32")
    if out.exists():
        raise FileExistsError(out)
    s = Shards(src)
    kv = vocab(src / "tekken.json")
    tmp, w = sections.stage_pack(out)
    try:
        with tempfile.TemporaryDirectory() as d:
            tokenizer.extract_metadata(kv, Path(d))
            config = Path(d) / "tokenizer" / "tokenizer.json"
            data = json.loads(config.read_bytes())
            data.update(
                pre_pattern=json.loads((src / "tekken.json").read_bytes())["config"]["pattern"],
                pre_pattern_source="Mistral Tekken v15 checkpoint",
            )
            config.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            for p in sorted((Path(d) / "tokenizer").iterdir()):
                w.add_file("tokenizer/" + p.name, str(p))
        names = sorted(
            k for k in s.index if k.startswith(DENSE) and ".experts." not in k and not k.endswith(SCALE)
        )
        tensors, parts, kept = {}, [], []
        for group in dense_order(names):
            coded = [k[: -len(".weight")] + SCALE in s.index for k in group]
            if len(set(coded)) != 1:
                raise ValueError(f"mixed formats in {group}")
            if not coded[0]:
                for k in group:
                    _, _, size, ty, dims = s.index[k]
                    parts.append(Stream(size, s.chunks(k)))
                    kept.append((k, ty, {"BF16": 30, "F32": 0}[ty], dims[::-1], size))
                continue
            pairs = [(k, s.index[k][4], *s.fp8(k)) for k in group]
            for k, dims, codes, _ in pairs:
                parts.append(codes)
                kept.append((k, "E4M3", 24, dims[::-1], len(codes)))
            for k, dims, _, scales in pairs:
                parts.append(scales)
                kept.append((k + "_scale", "E8M0", 24, [dims[1] // 32, dims[0]], len(scales)))
        for (k, ty, ty_id, dims, size), off in zip(kept, w.add_parts("gguf", parts, 256)):
            tensors[k] = dict(type=ty, type_id=ty_id, shape=dims, bytes=size, offset=off)
        w.add_chunks("experts", s.experts())
        vision = vision_parts(s, cfg)
        offsets = w.add_parts("vision/mmproj", [part for _, _, part in vision], 256)
        vision_tensors = {
            name: dict(type_id=ty, bytes=len(part) if isinstance(part, bytes) else part.size, offset=off)
            for (name, ty, part), off in zip(vision, offsets)
        }
        w.add_file("license", str(src / "LICENSE.md"))
        meta = dict(
            format="basalt",
            version=2,
            name=kv["general.name"],
            arch=ARCH,
            gguf_kv=kv,
            hf_config=cfg,
            tensors=tensors,
            vision_tensors=vision_tensors,
            license={"name": "Mistral 5 Ecosystem Open-Weight License"},
            checkpoint={
                "expert_layers": [*MOE, "mtp"],
                "expert_format": "E2M1, E8M0 groups of 32, row-major W1 S1 W2 S2",
            },
        )
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        w.close()
        sections.publish_pack(tmp, out, False)
    except BaseException:
        w.f.close()
        tmp.unlink(missing_ok=True)
        raise
    print("wrote", out, out.stat().st_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pack(args.checkpoint, args.out)
