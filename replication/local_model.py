"""Load verified local data only. No Hub calls, executable checkpoint format, or remote code."""

from pathlib import Path
import hashlib
import json
import sys

MODELS = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))


def verify(folder, family):
    pins = MODELS[family]["sha256"]
    paths = {}
    for name, expected in pins.items():
        assert Path(name).name == name
        path = (folder / name).resolve(strict=True)
        assert path.is_file()
        with path.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                raise ValueError(f"Local revision mismatch: {name}")
        paths[name] = path
    return paths


def load(folder, family, seed):
    import torch as t
    import transformers as tr
    import tokenizers, safetensors, huggingface_hub, numpy
    from transformers.modeling_utils import no_init_weights
    from safetensors import safe_open

    assert tr.__version__ == "4.57.6", "This hook interface requires transformers 4.57.6"
    assert t.cuda.is_available(), "A CUDA device is required for model runs"
    t.set_num_threads(1 if family == "llama" else 4)
    t.set_num_interop_threads(1)
    t.manual_seed(seed)
    t.set_float32_matmul_precision("highest")
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    t.backends.cudnn.benchmark = False
    paths = verify(folder, family)
    before = {k: (p.stat().st_size, p.stat().st_mtime_ns) for k, p in paths.items()}
    tok = tokenizers.Tokenizer.from_buffer(paths["tokenizer.json"].read_bytes())
    if family == "qwen2":
        config_class, model_class = tr.Qwen2Config, tr.Qwen2ForCausalLM
        expected = (28, 28, 4, 3584, 152064)
    else:
        assert family == "llama"
        config_class, model_class = tr.LlamaConfig, tr.LlamaForCausalLM
        expected = (32, 32, 8, 4096, 128256)
    raw = json.loads(paths["config.json"].read_bytes())
    assert raw["model_type"] == family
    cfg = config_class.from_dict(raw)
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    assert (
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.hidden_size,
        cfg.vocab_size,
    ) == expected
    assert cfg.attention_dropout == 0 and not getattr(cfg, "use_sliding_window", False)
    if family == "llama":
        assert cfg.bos_token_id == 128000 and cfg.rope_scaling["rope_type"] == "llama3"
    with no_init_weights():
        net = model_class(cfg)
    net.requires_grad_(False).eval()
    index = json.loads(paths["model.safetensors.index.json"].read_bytes())["weight_map"]
    params = net.state_dict()
    shards = {k for k in paths if k.endswith(".safetensors")}
    assert set(params) == set(index) and set(index.values()) == shards
    with t.no_grad():
        for shard in sorted(shards):
            with safe_open(str(paths[shard]), framework="pt", device="cpu") as source:
                assert set(source.keys()) == {k for k, part in index.items() if part == shard}
                for name in source.keys():
                    tensor = source.get_tensor(name)
                    dest = params[name]
                    assert (
                        tensor.dtype == t.bfloat16
                        and dest.dtype == t.float32
                        and tensor.shape == dest.shape
                    )
                    dest.copy_(tensor)
                    del tensor, dest
    del params
    assert before == {k: (p.stat().st_size, p.stat().st_mtime_ns) for k, p in paths.items()}
    net.to("cuda:0")
    assert all(p.dtype == t.float32 and p.is_cuda and not p.requires_grad for p in net.parameters())
    assert net.config._attn_implementation == "eager" and not net.training
    assert t.are_deterministic_algorithms_enabled() and not t.backends.cuda.matmul.allow_tf32
    assert not t.backends.cudnn.allow_tf32
    for layer in net.model.layers:
        attn = layer.self_attn
        assert attn.head_dim == 128 and attn.o_proj.bias is None
        assert attn.num_key_value_groups == expected[1] // expected[2]
        assert all(
            (p.bias is not None) == (family == "qwen2") for p in (attn.q_proj, attn.k_proj, attn.v_proj)
        )
    versions = {
        mod.__name__: str(mod.__version__)
        for mod in (t, tr, tokenizers, safetensors, huggingface_hub, numpy)
    }
    versions.update(
        python=sys.version.split()[0],
        gpu=t.cuda.get_device_name(0),
        cuda=t.version.cuda,
        dtype="float32",
        attention="eager",
        tf32=False,
    )
    return net, tok, versions
