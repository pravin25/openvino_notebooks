import gc
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov
import torch

REPO_URL = "https://github.com/ucasmjc/OpenHumanScale.git"
REPO_REVISION = "5ac7abdd111a520b3257b8417949ed4d551026c4"
CKPT_REPO_ID = "DAGroup-PKU/HumanWAM-Vanilla-Base"
CKPT_FILE = "pretrained/step_040000.pt"
WAN_REPO_ID = "Wan-AI/Wan2.2-TI2V-5B"
WAN_FILES = ["Wan2.2_VAE.pth", "examples/i2v_input.JPG"]

SUBS = ["vae", "trunk", "head_cache", "head"]
KV_RE = re.compile(r"(video_)?[kv]_\d+|cross_[kv]_\d+")


def cleanup_torchscript_cache():
    """
    Helper for removing cached model representation
    """
    torch._C._jit_clear_class_registry()
    torch.jit._recursive.concrete_type_store = torch.jit._recursive.ConcreteTypeStore()
    torch.jit._state._clear_class_state()


def download_weights(model_root):
    """Download only the files `infer_action` needs: the fine-tuned checkpoint and the Wan2.2 VAE."""
    from huggingface_hub import hf_hub_download

    model_root = Path(model_root)
    ckpt_path = hf_hub_download(CKPT_REPO_ID, CKPT_FILE, local_dir=model_root / CKPT_REPO_ID.split("/")[-1])
    wan_base = model_root / "wan_models"
    for name in WAN_FILES:
        hf_hub_download(WAN_REPO_ID, name, local_dir=wan_base / WAN_REPO_ID)
    # the DiffSynth-style loader of the model repository resolves `<base>/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth`
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(wan_base.resolve())
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    return Path(ckpt_path), wan_base / WAN_REPO_ID / WAN_FILES[1]


def build_model(repo_dir, ckpt_path):
    src_dir = Path(repo_dir) / "humanwam_vanilla"
    if str(src_dir / "src") not in sys.path:
        sys.path.insert(0, str(src_dir / "src"))
    from omegaconf import OmegaConf
    from humanwam.runtime import create_fastwam

    cfg = OmegaConf.to_container(OmegaConf.load(src_dir / "configs" / "_base_" / "model_ia.yaml"), resolve=False)["model"]
    cfg.pop("_target_")
    cfg.pop("model_class", None)
    cfg.update(
        action_dit_pretrained_path=None,
        skip_dit_load_from_pretrain=True,
        mot_compile_blocks=False,
        vae_compile_encoder=False,
    )
    model = create_fastwam(device="cpu", model_dtype=torch.float32, **cfg)
    model.load_checkpoint(str(ckpt_path))
    model.device = torch.device("cpu")
    return model.eval().requires_grad_(False)


def prepare_sample(image_path, height=256, width=320, seed=0):
    """Image in [-1, 1] plus a synthetic text context (the T5 text encoder is not part of this pipeline)."""
    from PIL import Image

    img = Image.open(image_path).convert("RGB").resize((width, height))
    image = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(127.5).sub(1.0)
    g = torch.Generator().manual_seed(seed)
    context = torch.randn(1, 128, 4096, generator=g) * 0.1
    context_mask = torch.ones(1, 128, dtype=torch.bool)
    proprio = torch.randn(16, generator=g) * 0.1
    return {"input_image": image, "context": context, "context_mask": context_mask, "proprio": proprio}


def infer_action(model, sample, num_steps=20, horizon=16, seed=0):
    with torch.no_grad():
        out = model.infer_action(
            prompt=None,
            input_image=sample["input_image"],
            action_horizon=horizon,
            proprio=sample["proprio"],
            context=sample["context"],
            context_mask=sample["context_mask"],
            num_inference_steps=num_steps,
            seed=seed,
        )
    return out["action"].numpy()


def run_pytorch_reference(model, sample, num_steps=20, horizon=16):
    """Run `infer_action` once in PyTorch and record example inputs of every sub-network."""
    inputs = {s: {} for s in SUBS}
    info = {}

    def keep(t):
        return t.detach().clone()

    orig_vae = model._encode_input_image_latents_tensor
    orig_pre = model._video_pre_dit
    orig_prefill = model.mot.prefill_video_cache
    orig_step = model._predict_action_noise_with_cache

    def vae_spy(input_image, tiled=False):
        inputs["vae"]["input_image"] = keep(input_image)
        return orig_vae(input_image=input_image, tiled=tiled)

    def pre_spy(**kw):
        for k in ("x", "timestep", "context", "context_mask"):
            inputs["trunk"][k] = keep(kw[k])
        out = orig_pre(**kw)
        info["video_seq_len"] = int(out["tokens"].shape[1])
        info["meta"] = out["meta"]
        return out

    def prefill_spy(**kw):
        inputs["trunk"]["video_attention_mask"] = keep(kw["video_attention_mask"])
        return orig_prefill(**kw)

    def text_emb_spy(_module, args):
        inputs["head_cache"].setdefault("context", keep(args[0]))

    def step_spy(**kw):
        head = inputs["head"]
        if not head:
            for k in ("latents_action", "timestep_action", "context", "context_mask", "attention_mask", "context_embedding_cache"):
                head[k] = keep(kw[k])
            for i, c in enumerate(kw["video_kv_cache"]):
                head[f"video_k_{i}"], head[f"video_v_{i}"] = keep(c["k"]), keep(c["v"])
            for i, (k, v) in enumerate(kw["cross_attn_kv_cache"]):
                head[f"cross_k_{i}"], head[f"cross_v_{i}"] = keep(k), keep(v)
        return orig_step(**kw)

    model._encode_input_image_latents_tensor = vae_spy
    model._video_pre_dit = pre_spy
    model.mot.prefill_video_cache = prefill_spy
    model._predict_action_noise_with_cache = step_spy
    handle = model.action_expert.text_embedding.register_forward_pre_hook(text_emb_spy)
    try:
        start = time.perf_counter()
        action = infer_action(model, sample, num_steps, horizon)
        latency = time.perf_counter() - start
    finally:
        handle.remove()
        for name in ("_encode_input_image_latents_tensor", "_video_pre_dit", "_predict_action_noise_with_cache"):
            delattr(model, name)
        del model.mot.prefill_video_cache
    return action, latency, {"inputs": inputs, **info}


def output_names(sub, num_layers):
    if sub == "vae":
        return ["latents"]
    if sub == "trunk":
        return [f"{kv}_{i}" for i in range(num_layers) for kv in ("k", "v")]
    if sub == "head_cache":
        return ["ctx_emb"] + [f"cross_{kv}_{i}" for i in range(num_layers) for kv in ("k", "v")]
    return ["pred"]


def make_fn(model, sub, video_seq_len):
    """Sub-network forward on a dict of named inputs, built from the same calls `infer_action` makes."""
    fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    num_layers = model.mot.num_layers

    if sub == "vae":

        def fn(i):
            return {"latents": model._encode_input_image_latents_tensor(input_image=i["input_image"], tiled=False)}

    elif sub == "trunk":

        def fn(i):
            pre = model._video_pre_dit(
                x=i["x"],
                timestep=i["timestep"],
                context=i["context"],
                context_mask=i["context_mask"],
                action=None,
                fuse_vae_embedding_in_latents=fuse,
                wrist_attention_gate=1.0,
                packed_wrist_latents=None,
            )
            kv = model.mot.prefill_video_cache(
                video_tokens=pre["tokens"],
                video_freqs=pre["freqs"],
                video_t_mod=pre["t_mod"],
                video_context_payload={"context": pre["context"], "mask": pre["context_mask"]},
                video_attention_mask=i["video_attention_mask"],
            )
            out = {}
            for n, c in enumerate(kv):
                out[f"k_{n}"], out[f"v_{n}"] = c["k"], c["v"]
            return out

    elif sub == "head_cache":

        def fn(i):
            ctx_emb = model.action_expert.text_embedding(i["context"])
            out = {"ctx_emb": ctx_emb}
            for n, (k, v) in enumerate(model.mot.prefill_cross_attn_cache("action", ctx_emb)):
                out[f"cross_k_{n}"], out[f"cross_v_{n}"] = k, v
            return out

    else:

        def fn(i):
            video_kv = [{"k": i[f"video_k_{j}"], "v": i[f"video_v_{j}"]} for j in range(num_layers)]
            cross_kv = [(i[f"cross_k_{j}"], i[f"cross_v_{j}"]) for j in range(num_layers)]
            pred = model._predict_action_noise_with_cache(
                latents_action=i["latents_action"],
                timestep_action=i["timestep_action"],
                context=i["context"],
                context_mask=i["context_mask"],
                video_kv_cache=video_kv,
                attention_mask=i["attention_mask"],
                video_seq_len=video_seq_len,
                context_embedding_cache=i["context_embedding_cache"],
                cross_attn_kv_cache=cross_kv,
            )
            return {"pred": pred}

    return fn


class SubNetworkWrapper(torch.nn.Module):
    def __init__(self, model, fn, in_names, out_names):
        super().__init__()
        self.model = model
        self.fn, self.in_names, self.out_names = fn, in_names, out_names
        # named forward arguments let the tracer name IR inputs; inputs unused by a sub-network are dropped
        src = f"def forward(self, {', '.join(in_names)}):\n    return self._run([{', '.join(in_names)}])\n"
        namespace = {}
        exec(src, namespace)  # nosec B102 - argument names are fixed sub-network input names
        self.forward = namespace["forward"].__get__(self)

    def _run(self, xs):
        out = self.fn(dict(zip(self.in_names, xs)))
        return tuple(out[k] for k in self.out_names)


def convert_subnetworks(model, captured, output_dir):
    output_dir = Path(output_dir)
    if all((output_dir / f"{sub}.xml").exists() for sub in SUBS):
        print(f"✅ Model already converted. You can find results in {output_dir}")
        return
    print("⌛ Conversion started. Be patient, it may takes some time.")
    num_layers = model.mot.num_layers
    for sub in SUBS:
        path = output_dir / f"{sub}.xml"
        if path.exists():
            continue
        print(f"⌛ Convert {sub} sub-network")
        example = captured["inputs"][sub]
        out_names = output_names(sub, num_layers)
        wrapper = SubNetworkWrapper(model, make_fn(model, sub, captured["video_seq_len"]), list(example), out_names).eval()
        with torch.no_grad():
            ov_model = ov.convert_model(wrapper, example_input=tuple(example.values()))
        for port in ov_model.inputs:
            name = next((n for n in port.get_names() if n in example), None)
            if name is None:
                raise RuntimeError(f"IR input {port.get_names()} is not mapped to a sub-network input")
            port.get_tensor().set_names({name})
        ov_model.reshape({port: ov.PartialShape(list(example[port.any_name].shape)) for port in ov_model.inputs})
        for port, name in zip(ov_model.outputs, out_names):
            port.get_tensor().set_names({name})
        ov.save_model(ov_model, path)
        del ov_model, wrapper
        cleanup_torchscript_cache()
        gc.collect()
        print(f"✅ {sub} sub-network successfully converted")
    print(f"✅ Model successfully converted and can be found in {output_dir}")


def compress_subnetworks(fp16_dir, int8_dir, subs=("trunk", "head_cache", "head")):
    """Data-free INT8 symmetric weight compression (activations stay floating point). The VAE stays FP16."""
    import nncf

    fp16_dir, int8_dir = Path(fp16_dir), Path(int8_dir)
    core = ov.Core()
    for sub in subs:
        path = int8_dir / f"{sub}.xml"
        if path.exists():
            print(f"✅ {sub} already compressed")
            continue
        print(f"⌛ Compress {sub} weights")
        compressed = nncf.compress_weights(core.read_model(fp16_dir / f"{sub}.xml"), mode=nncf.CompressWeightsMode.INT8_SYM)
        ov.save_model(compressed, path, compress_to_fp16=False)
        del compressed
        gc.collect()
        print(f"✅ {sub} weights successfully compressed")


def default_device():
    core = ov.Core()
    gpus = [d for d in core.available_devices if d.startswith("GPU")]
    discrete = [d for d in gpus if core.get_property(d, ov.properties.device.type()) == ov.properties.device.Type.DISCRETE]
    return (discrete or gpus or ["CPU"])[0]


def is_integrated_gpu(core, device):
    return device.startswith("GPU") and core.get_property(device, ov.properties.device.type()) == ov.properties.device.Type.INTEGRATED


def kv_f16(model):
    """Exchange KV caches as f16 at the model boundary instead of converting f32 tensors on every call."""
    ppp = ov.preprocess.PrePostProcessor(model)
    for i, port in enumerate(model.inputs):
        if KV_RE.fullmatch(port.any_name):
            ppp.input(i).tensor().set_element_type(ov.Type.f16)
    for i, port in enumerate(model.outputs):
        if KV_RE.fullmatch(port.any_name):
            ppp.output(i).tensor().set_element_type(ov.Type.f16)
    return ppp.build()


class OVSubNetwork:
    def __init__(self, core, ir_path, device, config=None, f16_kv=False):
        model = core.read_model(ir_path)
        if f16_kv:
            model = kv_f16(model)
        compiled = core.compile_model(model, device, config or {})
        self.compiled, self.device = compiled, device
        self.request = compiled.create_infer_request()
        # names are taken from the original model: a compiled model may report a different tensor name for a port
        self.index = {port.any_name: i for i, port in enumerate(model.inputs)}
        self.compiled_names = [port.any_name for port in compiled.inputs]
        self.types = [port.get_element_type().to_dtype() for port in compiled.inputs]
        self.out_names = [port.any_name for port in model.outputs]
        self.compiled_out_names = [port.any_name for port in compiled.outputs]
        self.context = core.get_default_context(device) if device.startswith("GPU") else None
        self.ms = []

    def set(self, name, x, on_device=False):
        """on_device=True uploads step-invariant inputs once into a device tensor."""
        if name not in self.index:
            return
        i = self.index[name]
        array = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        tensor = ov.Tensor(np.ascontiguousarray(array.astype(self.types[i], copy=False)))
        if on_device and self.context is not None:
            remote = self.context.create_tensor(tensor.get_element_type(), tensor.get_shape(), {})
            remote.copy_from(tensor)
            self.request.set_tensor(self.compiled_names[i], remote)
        else:
            self.request.set_input_tensor(i, tensor)

    def bind_device_output(self, out_name, consumer, in_name):
        """Write `out_name` into a device tensor and give `consumer` its own device tensor for `in_name`.
        Returns (src, dst); `dst.copy_from(src)` moves the data on the GPU without a host round trip."""
        port = self.compiled.outputs[self.out_names.index(out_name)]
        src = self.context.create_tensor(port.get_element_type(), port.get_shape(), {})
        self.request.set_tensor(self.compiled_out_names[self.out_names.index(out_name)], src)
        dst = consumer.context.create_tensor(port.get_element_type(), port.get_shape(), {})
        consumer.request.set_tensor(consumer.compiled_names[consumer.index[in_name]], dst)
        return src, dst

    def run(self, feeds, skip=()):
        for name, x in feeds.items():
            self.set(name, x)
        start = time.perf_counter()
        # infer() would read every output back to the host, including device-resident KV outputs
        self.request.start_async()
        self.request.wait()
        self.ms.append((time.perf_counter() - start) * 1000)
        return {n: torch.from_numpy(self.request.get_output_tensor(i).data) for i, n in enumerate(self.out_names) if n not in skip}


class OVHumanWAMPipeline:
    """Runs the original `infer_action` host code (scheduler, masks, proprio) with the four sub-networks on OpenVINO."""

    def __init__(self, model, ir_paths, devices, captured, device_kv=True):
        core = ov.Core()
        # VAE and video DiT weights live in the IRs now
        for module in (model.vae, model.video_expert):
            module.to("meta")
        gc.collect()
        self.model, self.nets = model, {}
        for sub in SUBS:
            device = devices[sub]
            config = {"PERFORMANCE_HINT": "LATENCY"}
            if sub == "vae" and is_integrated_gpu(core, device):
                config["INFERENCE_PRECISION_HINT"] = "f32"
            gpu = device.startswith("GPU")
            print(f"⌛ Compile {sub} on {device}")
            self.nets[sub] = OVSubNetwork(core, ir_paths[sub], device, config, f16_kv=gpu and sub != "vae")
        self._install(captured["video_seq_len"], captured["meta"], device_kv)

    def _install(self, video_seq_len, meta, device_kv):
        model, nets, state = self.model, self.nets, {}
        num_layers = model.mot.num_layers
        head = nets["head"]
        # KV caches stay on the GPU when the producers and the head share one GPU: one device-to-device copy per sample
        gpu_kv = device_kv and head.context is not None and nets["trunk"].device == nets["head_cache"].device == head.device
        copies, kv_outputs = {"trunk": [], "head_cache": []}, set()
        if gpu_kv:
            for i in range(num_layers):
                for kv in ("k", "v"):
                    copies["trunk"].append(nets["trunk"].bind_device_output(f"{kv}_{i}", head, f"video_{kv}_{i}"))
                    copies["head_cache"].append(nets["head_cache"].bind_device_output(f"cross_{kv}_{i}", head, f"cross_{kv}_{i}"))
                    kv_outputs |= {f"{kv}_{i}", f"cross_{kv}_{i}"}

        def copy_kv(sub):
            for src, dst in copies[sub]:
                dst.copy_from(src)

        model._encode_input_image_latents_tensor = lambda input_image, tiled=False: nets["vae"].run({"input_image": input_image})["latents"]

        def pre_dit(**kw):
            # only the token count is read by the host code; the trunk IR recomputes everything else
            state["trunk_in"] = {k: kw[k] for k in ("x", "timestep", "context", "context_mask")}
            return {"tokens": torch.empty(1, video_seq_len, 0), "meta": meta, "freqs": None, "t_mod": None, "context": None, "context_mask": None}

        def prefill(**kw):
            out = nets["trunk"].run({**state["trunk_in"], "video_attention_mask": kw["video_attention_mask"]}, kv_outputs)
            copy_kv("trunk")
            return [{"k": out.get(f"k_{i}"), "v": out.get(f"v_{i}")} for i in range(num_layers)]

        def text_embedding(context):
            out = nets["head_cache"].run({"context": context}, kv_outputs)
            copy_kv("head_cache")
            state["cross"] = [(out.get(f"cross_k_{i}"), out.get(f"cross_v_{i}")) for i in range(num_layers)]
            return out["ctx_emb"]

        def step(**kw):
            if state.get("video_kv") is not kw["video_kv_cache"]:
                state["video_kv"] = kw["video_kv_cache"]
                for i, c in enumerate([] if gpu_kv else kw["video_kv_cache"]):
                    head.set(f"video_k_{i}", c["k"], device_kv)
                    head.set(f"video_v_{i}", c["v"], device_kv)
                for i, (k, v) in enumerate([] if gpu_kv else kw["cross_attn_kv_cache"]):
                    head.set(f"cross_k_{i}", k, device_kv)
                    head.set(f"cross_v_{i}", v, device_kv)
                for name in ("context", "context_mask", "attention_mask", "context_embedding_cache"):
                    head.set(name, kw[name])
            return head.run({"latents_action": kw["latents_action"], "timestep_action": kw["timestep_action"]})["pred"].clone()

        model._video_pre_dit = pre_dit
        model.mot.prefill_video_cache = prefill
        model.action_expert.text_embedding.forward = text_embedding
        model.mot.prefill_cross_attn_cache = lambda _name, _ctx_emb: state["cross"]
        model._predict_action_noise_with_cache = step

    def __call__(self, sample, num_steps=20, horizon=16, seed=0):
        return infer_action(self.model, sample, num_steps, horizon, seed)

    def reset_timings(self):
        for net in self.nets.values():
            net.ms.clear()

    def timings(self, runs):
        return {sub: round(sum(net.ms) / runs, 1) for sub, net in self.nets.items()}


def compare(actual, reference):
    a, r = actual.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
    cos = float(a @ r / (np.linalg.norm(a) * np.linalg.norm(r) + 1e-30))
    return {"cosine_similarity": cos, "max_abs_diff": float(np.abs(a - r).max())}


def plot_action(ov_action, torch_action, arm_dim=8):
    """Position (xyz) and gripper channels of both arms; values are in the model's normalized action space."""
    import matplotlib.pyplot as plt

    num_arms = ov_action.shape[1] // arm_dim
    fig, axes = plt.subplots(1, num_arms, figsize=(6 * num_arms, 4), squeeze=False)
    for arm, ax in enumerate(axes[0]):
        for j, label in enumerate(["x", "y", "z", "gripper"]):
            idx = arm * arm_dim + (j if j < 3 else arm_dim - 1)
            (line,) = ax.plot(ov_action[:, idx], label=f"{label} (OpenVINO)")
            ax.plot(torch_action[:, idx], "--", color=line.get_color(), alpha=0.6, label=f"{label} (PyTorch)")
        ax.set_title(f"Arm {arm}")
        ax.set_xlabel("action step")
        ax.grid(True)
    axes[0][0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig
