"""Run a RightSize Bench pointer decision model (published on the Hugging Face Hub).

This file is copied as-is into each decision-model repo (``rightsize_pointer.py``),
so it depends only on torch, transformers, peft, safetensors and huggingface_hub.

    from rightsize_pointer import RightSizePointer

    model = RightSizePointer.from_pretrained("unionai/rightsize-rl-qwen3-1.7b")
    row = datasets.load_dataset("unionai/rightsize-bench", "jobs", split="test")[0]
    messages = [{"role": "system", "content": row["prompt_system"]},
                {"role": "user", "content": row["prompt_user"]}]
    model.request(messages)        # {"memory": "1.5Gi", "cpu": "1", "gpu": "none"}
    model.probabilities(messages)  # calibrated P(cell) for each axis

The model scores the options written at the end of the prompt (memory, cpu,
gpu). It is a Qwen3-1.7B torso with a LoRA adapter and three pointer heads: for
each axis, the hidden state at the prompt's last token is compared with the
hidden state at each option's last token. ``request`` follows the read-out the
release chose on the validation split (``rightsize_config.json``: ``readout``):
``"argmax"`` (the most likely option per axis, the ``-argmax`` rows of the
benchmark) or ``"decoded"`` (the benchmark's cost-aware read-out,
``resource_tuner.bench_all.scoring.decode`` in
https://github.com/unionai-oss/model-factory: no GPU when P(none) >= the tuned
``gpu_threshold``, memory by the lowest expected cost under ``decoder.mem_cost``,
CPU and the GPU cell by the highest chance of landing within margin of the need,
``decoder.cpu_hit`` / ``decoder.gpu_hit``) or ``"joint-emp"`` (the paper's recommended
read-out: the request with the lowest expected cost ratio over all 4,896 joint requests, from
tables of what each request costs pods whose label is each cell, measured on the validation pods;
``joint_tables.safetensors``, one pair per calibration). A config without ``readout`` (releases
through k8s-2) reads out argmax.

Imports are inside functions so that the module can be imported (and copied)
without the model stack installed.
"""

from __future__ import annotations

import json
import os

CONFIG_FILE = "rightsize_config.json"
HEAD_FILE = "decision_head.safetensors"
TABLES_FILE = "joint_tables.safetensors"
#: The cost models the joint-emp tables are built under (``bench_all.scoring.CALIBRATIONS``).
CALIBRATIONS = ("k8s-2", "rt-k8sval-3")


def option_offsets(tok, chat_text: str, keys, options) -> list[list[int]]:
    """Offsets, counted back from the last prompt token, of each option's last token.

    Every RightSize prompt ends with the same options block and answer line, so
    these offsets are the same for every prompt a tokenizer encodes."""
    enc = tok(chat_text, add_special_tokens=False, return_offsets_mapping=True)
    spans, n = enc["offset_mapping"], len(enc["input_ids"])
    base = chat_text.rindex("### Options\n")

    def last_token_of(char_end: int) -> int:
        for i, (a, b) in enumerate(spans):
            if a < char_end <= b:
                return i
        raise ValueError(f"no token covers character {char_end}")

    out = []
    for key, opts in zip(keys, options):
        pos = chat_text.index(f"{key}: ", base) + len(key) + 2
        offs = []
        for opt in opts:
            pos = chat_text.index(opt, pos) + len(opt)
            offs.append(n - 1 - last_token_of(pos))
        out.append(offs)
    return out


def head_module(hidden: int, n_axes: int = 3, d: int = 256):
    """The three pointer heads: q(answer slot) . k(option token) / sqrt(d), per axis."""
    import torch

    class TriPointer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(n_axes):
                self.register_buffer(f"off{i}", torch.zeros(1, dtype=torch.long))
            self.norm = torch.nn.LayerNorm(hidden)
            self.q = torch.nn.ModuleList([torch.nn.Linear(hidden, d) for _ in range(n_axes)])
            self.k = torch.nn.ModuleList([torch.nn.Linear(hidden, d) for _ in range(n_axes)])
            self.scale = d ** -0.5

        def load_state_dict(self, state, strict=True):  # offsets are buffers of varying length
            for i in range(n_axes):
                setattr(self, f"off{i}", state[f"off{i}"].clone())
            return super().load_state_dict(state, strict=strict)

        def forward(self, H, last):
            b = torch.arange(H.size(0), device=H.device)
            a = self.norm(H[b, last].float())
            out = []
            for i in range(len(self.q)):
                off = getattr(self, f"off{i}")
                opts = self.norm(H[b[:, None], last[:, None] - off[None, :]].float())
                out.append((self.q[i](a)[:, None, :] * self.k[i](opts)).sum(-1) * self.scale)
            return out

    return TriPointer()


def _matvec(M: list[list[float]], p: list[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, p)) for row in M]


def _normalized(p: list[float]) -> list[float]:
    s = sum(p)
    return [x / max(s, 1e-12) for x in p]


def decode(probs: list[list[float]], config: dict) -> list[int]:
    """The decoded read-out: option indices (memory, cpu, gpu) from P(option) per axis,
    as ``bench_all.scoring.decode`` with the release's matrices and threshold."""
    dec = config["decoder"]
    pm, pc, pg = (_normalized(list(p)) for p in probs)
    em = _matvec(dec["mem_cost"], pm)
    m = min(range(len(em)), key=em.__getitem__)
    hc = _matvec(dec["cpu_hit"], pc)
    c = max(range(len(hc)), key=lambda i: hc[i] + 1e-6 * i)
    if pg[0] >= config["gpu_threshold"]:
        return [m, c, 0]
    hg = _matvec(dec["gpu_hit"], _normalized(pg[1:]))
    return [m, c, 1 + max(range(len(hg)), key=lambda i: hg[i] + 1e-6 * i)]


#: two requests whose expected ratios are this close (relative) cost the same. The tables price many
#: neighbouring requests (almost) identically, so fp32-vs-bf16 noise in the probabilities can flip the
#: argmin between them; no tie rule reproduces the benchmark's float32 argmin in every case, so
#: ``decode_joint`` keeps that argmin and the release's verification counts such flips as ties.
TIE_RTOL = 1e-6


def decode_joint(probs: list[list[float]], tc, tg) -> list[int]:
    """The joint-emp read-out (``offline_decode.expected_ratio`` then ``decode_joint``):
    E[ratio of request a] = P(no GPU) sum_{j,k} P(mem=j) P(cpu=k) tc[j*n_cpu+k, a]
    + sum_g P(GPU cell g) tg[g, a], minimized over every joint request a. ``tc`` [n_mem*n_cpu, n_act]
    and ``tg`` [n_gpu-1, n_act] are torch tensors; returns (memory, cpu, gpu) option indices."""
    import torch

    pm, pc, pg = (torch.tensor(_normalized(list(p)), dtype=torch.float64) for p in probs)
    joint = (pm[:, None] * pc[None, :]).reshape(-1)
    # float64 sums rounded to float32 before the argmin, as offline_decode stores them: near-ties
    # (~1e-8 apart) then break the same way as in the benchmark, given the same probabilities
    e = (pg[0] * (joint @ tc.double()) + pg[1:] @ tg.double()).float()
    a = int(torch.argmin(e))
    n_cpu, n_gpu = len(pc), len(pg)
    return [a // (n_cpu * n_gpu), (a // n_gpu) % n_cpu, a % n_gpu]


def load_tables(path: str, calibration: str = "k8s-2"):
    """(tc, tg) of one calibration from a repo's ``joint_tables.safetensors``."""
    from safetensors.torch import load_file

    t = load_file(os.path.join(path, TABLES_FILE))
    return t[f"tc.{calibration}"], t[f"tg.{calibration}"]


class RightSizePointer:
    def __init__(self, tok, model, head, config: dict, device):
        self.tok, self.model, self.head, self.config, self.device = tok, model, head, config, device

    @classmethod
    def from_pretrained(cls, repo_or_path: str, revision: str | None = None, device: str | None = None,
                        dtype=None) -> "RightSizePointer":
        import torch
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        path = repo_or_path
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(repo_or_path, revision=revision)
        with open(os.path.join(path, CONFIG_FILE)) as f:
            config = json.load(f)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(config["base_model"])
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        base = AutoModel.from_pretrained(config["base_model"], dtype=dtype, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base, path).to(device).eval()
        head = head_module(model.config.hidden_size, len(config["keys"]), config["head_dim"]).to(device)
        head.load_state_dict({k: v.to(device) for k, v in load_file(os.path.join(path, HEAD_FILE)).items()})
        head.eval()
        out = cls(tok, model, head, config, device)
        out.path = path
        return out

    def _chat_text(self, messages: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def logits(self, messages: list[dict]) -> list[list[float]]:
        """Uncalibrated scores for every option on every axis."""
        import torch

        ids = self.tok(self._chat_text(messages), add_special_tokens=False)["input_ids"][-self.config["max_len"]:]
        x = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            H = self.model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state
            out = self.head(H, torch.tensor([len(ids) - 1], device=self.device))
        return [z[0].float().cpu().tolist() for z in out]

    def probabilities(self, messages: list[dict]) -> dict[str, list[float]]:
        """P(option) per axis, temperature-scaled on the logits (fitted on the validation split)."""
        import torch

        out = {}
        for key, z, t in zip(self.config["keys"], self.logits(messages), self.config["temperatures"]):
            out[key] = torch.softmax(torch.tensor(z) / t, dim=0).tolist()
        return out

    def request(self, messages: list[dict], readout: str | None = None, calibration: str = "k8s-2") -> dict[str, str]:
        """The request, read out as the release chose on validation (``config["readout"]``),
        or as ``readout`` says: ``"joint-emp"``, ``"decoded"`` or ``"argmax"`` (the most likely
        option per axis). ``calibration`` picks the joint-emp tables' cost model."""
        readout = readout or self.config.get("readout", "argmax")
        probs = self.probabilities(messages)
        keys, options = self.config["keys"], self.config["options"]
        if readout == "joint-emp":
            if not hasattr(self, "_tables"):
                self._tables = {}
            if calibration not in self._tables:
                self._tables[calibration] = load_tables(self.path, calibration)
            idx = decode_joint([probs[k] for k in keys], *self._tables[calibration])
        elif readout == "decoded":
            idx = decode([probs[k] for k in keys], self.config)
        elif readout == "argmax":
            idx = [max(range(len(opts)), key=probs[k].__getitem__) for k, opts in zip(keys, options)]
        else:
            raise ValueError(f"unknown readout {readout!r}")
        return {k: opts[i] for k, opts, i in zip(keys, options, idx)}
