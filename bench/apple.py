"""Standalone Apple MLX (GPU) and Core ML benchmark for CleanJepa LeWM direct CLS rollout."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _load_model(path: str):
    import cleanjepa

    model, bundle = cleanjepa.from_pretrained(path, device="cpu", return_config=True)
    model.eval()
    if bundle.get("format") != "cleanjepa/v2" or bundle.get("kind") != "world_model":
        raise ValueError(
            f"Expected cleanjepa/v2 world_model bundle, got {bundle.get('format')!r}/{bundle.get('kind')!r}."
        )
    if not (
        isinstance(model, cleanjepa.JEPAWorldModel)
        and model.representation == "cls"
        and model.head_mode == "direct"
        and model.pred_input is None
        and model.history_size >= 1
        and isinstance(model.predictor, cleanjepa.ARPredictor)
        and isinstance(model.pred_head, cleanjepa.MLPProjector)
    ):
        raise ValueError(
            "Only CleanJepa LeWM direct CLS JEPAWorldModel with ARPredictor and MLPProjector is supported."
        )
    return model


def _f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).contiguous().numpy()


def _fold_linear_bn(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    f64 = lambda t: t.detach().cpu().numpy().astype(np.float64)
    var, mean = f64(bn.running_var), f64(bn.running_mean)
    gamma = f64(bn.weight) if bn.weight is not None else np.ones_like(var)
    beta = f64(bn.bias) if bn.bias is not None else np.zeros_like(var)
    scale = gamma / np.sqrt(var + float(bn.eps))
    w, b = f64(lin.weight), f64(lin.bias) if lin.bias is not None else np.zeros(lin.out_features)
    return (w * scale[:, None]).astype(np.float32), ((b - mean) * scale + beta).astype(np.float32)


def _causal_mask(hist: int) -> np.ndarray:
    return np.where(np.triu(np.ones((hist, hist), dtype=bool), 1), -1e9, 0.0).astype(np.float32)[
        None, None
    ]


def _errors(actual: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    if actual.shape != ref.shape or not np.all(np.isfinite(actual)):
        raise ValueError(f"Invalid output: shape={actual.shape} expected={ref.shape}.")
    ref64 = ref.astype(np.float64)
    diff = np.abs(actual.astype(np.float64) - ref64)
    max_abs = float(diff.max())
    rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref64)), 1e-12))
    rel_inf = float(max_abs / max(float(np.abs(ref64).max()), 1e-12))
    return max_abs, rel_l2, rel_inf


def _time_runs(fn, warmup: int, runs: int) -> tuple[object, float, float]:
    for _ in range(warmup):
        fn()
    times_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        out = fn()
        times_ms[i] = (time.perf_counter() - t0) * 1e3
    return out, float(np.percentile(times_ms, 50)), float(np.percentile(times_ms, 95))


def _build_mlx(model, hist_np: np.ndarray, act_seq_np: np.ndarray, steps: int):
    import mlx.core as mx
    import mlx.nn as mx_nn

    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal GPU is not available.")
    mx.set_default_device(mx.gpu)
    hist, dim = int(model.history_size), int(model.embed_dim)
    tensors: list[mx.array] = []

    def arr(x) -> mx.array:
        a = mx.array(x, dtype=mx.float32)
        tensors.append(a)
        return a

    lin = lambda m: (arr(_f32(m.weight).T.copy()), arr(_f32(m.bias)))
    ln_p = lambda m: (arr(_f32(m.weight)), arr(_f32(m.bias)), float(m.eps))
    ones, zeros, mask = (
        arr(np.ones(dim, dtype=np.float32)),
        arr(np.zeros(dim, dtype=np.float32)),
        arr(_causal_mask(hist)),
    )
    (act0_w, act0_b), (act1_w, act1_b) = (
        lin(model.action_encoder.net[0]),
        lin(model.action_encoder.net[2]),
    )
    frame_pos = arr(_f32(model.predictor.frame_pos[:, :hist, :]))
    blocks = [
        (
            int(b.heads),
            int(b.dim_head),
            float(b.dim_head) ** -0.5,
            float(b.norm1.eps),
            float(b.norm2.eps),
            lin(b.ada[1]),
            ln_p(b.attn_norm),
            arr(_f32(b.to_qkv.weight).T.copy()),
            lin(b.to_out[0]),
            ln_p(b.mlp[0]),
            lin(b.mlp[1]),
            lin(b.mlp[4]),
        )
        for b in model.predictor.layers
    ]
    norm_w, norm_b, norm_eps = ln_p(model.predictor.norm)
    hw0, hb0 = _fold_linear_bn(model.pred_head.net[0], model.pred_head.net[1])
    (head0_w, head0_b), (head1_w, head1_b) = (
        (arr(hw0.T.copy()), arr(hb0)),
        lin(model.pred_head.net[3]),
    )
    head_act = mx_nn.silu if isinstance(model.pred_head.net[2], nn.SiLU) else mx_nn.gelu
    relu_out = bool(model.pred_head.relu_out)
    hist_mx, acts0_mx, act_seq_mx = (
        arr(hist_np),
        arr(np.ascontiguousarray(act_seq_np[:, :hist, :])),
        arr(act_seq_np),
    )
    mx.eval(*tensors)

    @mx.compile
    def step_fn(z: mx.array, a: mx.array) -> mx.array:
        B = z.shape[0]
        cond_silu = mx_nn.silu(mx_nn.silu(a @ act0_w + act0_b) @ act1_w + act1_b)
        x = z + frame_pos
        for (
            heads,
            dh,
            scale,
            eps1,
            eps2,
            (ada_w, ada_b),
            (an_w, an_b, eps_a),
            qkv_w,
            (out_w, out_b),
            (mn_w, mn_b, eps_m),
            (fc1_w, fc1_b),
            (fc2_w, fc2_b),
        ) in blocks:
            sm, cm, gm, sf, cf, gf = mx.split(cond_silu @ ada_w + ada_b, 6, axis=-1)
            h = mx.fast.layer_norm(
                mx.fast.layer_norm(x, ones, zeros, eps1) * (1.0 + cm) + sm, an_w, an_b, eps_a
            )
            q, k, v = [
                t.reshape(B, hist, heads, dh).transpose(0, 2, 1, 3)
                for t in mx.split(h @ qkv_w, 3, axis=-1)
            ]
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
            x = x + gm * (attn.transpose(0, 2, 1, 3).reshape(B, hist, heads * dh) @ out_w + out_b)
            h = mx.fast.layer_norm(
                mx.fast.layer_norm(x, ones, zeros, eps2) * (1.0 + cf) + sf, mn_w, mn_b, eps_m
            )
            x = x + gf * (mx_nn.gelu(h @ fc1_w + fc1_b) @ fc2_w + fc2_b)
        last = mx.fast.layer_norm(x[:, hist - 1, :], norm_w, norm_b, norm_eps)
        out = head_act(last @ head0_w + head0_b) @ head1_w + head1_b
        return mx.maximum(out, 0.0) if relu_out else out

    def run_step():
        y = step_fn(hist_mx, acts0_mx)
        mx.eval(y)
        return y

    def run_rollout():
        win, preds = hist_mx, []
        for k in range(steps):
            nxt = step_fn(win, act_seq_mx[:, k : k + hist, :])
            preds.append(nxt)
            if k + 1 < steps:
                win = mx.concatenate([win[:, 1:, :], nxt[:, None, :]], axis=1)
        y = mx.stack(preds, axis=1)
        mx.eval(y)
        return y

    return run_step, run_rollout, lambda y: np.array(y, dtype=np.float32), str(mx.default_device())


class _CoreMLStep(nn.Module):
    def __init__(self, model, batch: int):
        super().__init__()
        self.batch, self.hist, self.dim = batch, int(model.history_size), int(model.embed_dim)
        self.action_encoder, self.layers, self.norm = (
            model.action_encoder,
            model.predictor.layers,
            model.predictor.norm,
        )
        self.head1 = model.pred_head.net[3]
        self.head_silu, self.relu_out = (
            isinstance(model.pred_head.net[2], nn.SiLU),
            bool(model.pred_head.relu_out),
        )
        hw0, hb0 = _fold_linear_bn(model.pred_head.net[0], model.pred_head.net[1])
        for name, t in [
            (
                "frame_pos",
                model.predictor.frame_pos[:, : self.hist, :].detach().to(torch.float32).clone(),
            ),
            ("ones", torch.ones(self.dim, dtype=torch.float32)),
            ("zeros", torch.zeros(self.dim, dtype=torch.float32)),
            ("mask", torch.from_numpy(_causal_mask(self.hist))),
            ("hw0", torch.from_numpy(hw0)),
            ("hb0", torch.from_numpy(hb0)),
        ]:
            self.register_buffer(name, t)

    def forward(self, history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        cond_silu = F.silu(self.action_encoder(actions))
        x = history + self.frame_pos
        for blk in self.layers:
            heads, dh, inner = int(blk.heads), int(blk.dim_head), int(blk.heads) * int(blk.dim_head)
            sm, cm, gm, sf, cf, gf = torch.split(blk.ada[1](cond_silu), self.dim, dim=-1)
            h = blk.attn_norm(
                F.layer_norm(x, (self.dim,), self.ones, self.zeros, float(blk.norm1.eps))
                * (1.0 + cm)
                + sm
            )
            q, k, v = [
                t.reshape(self.batch, self.hist, heads, dh).transpose(1, 2)
                for t in torch.split(blk.to_qkv(h), inner, dim=-1)
            ]
            attn = torch.matmul(
                torch.softmax(
                    torch.matmul(q, k.transpose(-2, -1)) * (dh**-0.5) + self.mask, dim=-1
                ),
                v,
            )
            x = x + gm * blk.to_out[0](attn.transpose(1, 2).reshape(self.batch, self.hist, inner))
            h = blk.mlp[0](
                F.layer_norm(x, (self.dim,), self.ones, self.zeros, float(blk.norm2.eps))
                * (1.0 + cf)
                + sf
            )
            x = x + gf * blk.mlp[4](F.gelu(blk.mlp[1](h)))
        h = F.linear(self.norm(x[:, self.hist - 1, :]), self.hw0, self.hb0)
        out = self.head1(F.silu(h) if self.head_silu else F.gelu(h))
        return torch.relu(out) if self.relu_out else out


def _build_coreml(model, hist_np: np.ndarray, act_seq_np: np.ndarray, steps: int):
    import coremltools as ct

    batch, hist, dim = hist_np.shape
    act_dim = act_seq_np.shape[-1]
    ex = (
        torch.zeros(batch, hist, dim, dtype=torch.float32),
        torch.zeros(batch, hist, act_dim, dtype=torch.float32),
    )
    with torch.no_grad():
        traced = torch.jit.trace(_CoreMLStep(model, batch).eval(), ex)
    inputs = [
        ct.TensorType(name="history", shape=(batch, hist, dim), dtype=np.float32),
        ct.TensorType(name="actions", shape=(batch, hist, act_dim), dtype=np.float32),
    ]
    mlmodel = ct.convert(
        traced,
        inputs=inputs,
        outputs=[ct.TensorType(name="next_state")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.ALL,
    )
    acts0_np = np.ascontiguousarray(act_seq_np[:, :hist, :], dtype=np.float32)
    win_z, win_a = (
        np.empty((batch, hist, dim), dtype=np.float32),
        np.empty((batch, hist, act_dim), dtype=np.float32),
    )
    preds = np.empty((batch, steps, dim), dtype=np.float32)

    def run_step():
        return mlmodel.predict({"history": hist_np, "actions": acts0_np})["next_state"]

    def run_rollout():
        np.copyto(win_z, hist_np)
        for k in range(steps):
            np.copyto(win_a, act_seq_np[:, k : k + hist, :])
            nxt = mlmodel.predict({"history": win_z, "actions": win_a})["next_state"]
            preds[:, k, :] = nxt
            if k + 1 < steps:
                win_z[:, :-1, :], win_z[:, -1, :] = win_z[:, 1:, :], nxt
        return preds

    return (
        run_step,
        run_rollout,
        lambda y: np.array(y, dtype=np.float32, copy=True),
        "CoreML(ALL,fp32)",
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Benchmark CleanJepa LeWM direct CLS rollout on MLX or Core ML."
    )
    p.add_argument("path", help="Path to a cleanjepa/v2 pretrained world-model directory.")
    p.add_argument("--backend", choices=("mlx", "coreml"), default="mlx")
    for name, default in (
        ("--batch", 1),
        ("--steps", 8),
        ("--runs", 50),
        ("--warmup", 10),
        ("--seed", 0),
    ):
        p.add_argument(name, type=int, default=default)
    args = p.parse_args()
    if args.batch < 1 or args.steps < 1 or args.runs < 1 or args.warmup < 0:
        p.error("--batch, --steps, --runs must be >= 1 and --warmup >= 0.")

    model = _load_model(args.path)
    hist, dim, act_dim = int(model.history_size), int(model.embed_dim), int(model.action_dim)
    rng = np.random.default_rng(args.seed)
    hist_np = np.ascontiguousarray(rng.standard_normal((args.batch, hist, dim)), dtype=np.float32)
    act_seq_np = np.ascontiguousarray(
        rng.standard_normal((args.batch, hist - 1 + args.steps, act_dim)), dtype=np.float32
    )
    with torch.no_grad():
        hist_t, act_seq_t = torch.from_numpy(hist_np), torch.from_numpy(act_seq_np)
        ref_next = model.predict(hist_t, model.encode_actions(act_seq_t[:, :hist, :]))[
            :, -1
        ].numpy()
        ref_rollout = model.rollout(hist_t, act_seq_t)[:, hist:].numpy()

    run_step, run_rollout, to_np, device = (_build_mlx if args.backend == "mlx" else _build_coreml)(
        model, hist_np, act_seq_np, args.steps
    )
    step_out, step_med, step_p95 = _time_runs(run_step, args.warmup, args.runs)
    step_err = _errors(to_np(step_out), ref_next)
    roll_out, roll_med, roll_p95 = _time_runs(run_rollout, args.warmup, args.runs)
    roll_err = _errors(to_np(roll_out), ref_rollout)
    if max(step_err[1], roll_err[1]) > 1e-4:
        raise ValueError(f"FP32 mismatch: {step_err}, {roll_err}")
    depth, heads = (
        len(model.predictor.layers),
        (int(model.predictor.layers[0].heads) if model.predictor.layers else 0),
    )
    print(
        f"backend={args.backend} device={device} B={args.batch} H={hist} D={dim} A={act_dim} depth={depth} heads={heads} steps={args.steps} warmup={args.warmup} runs={args.runs}"
    )
    print(
        f"next_state  shape={ref_next.shape} max_abs={step_err[0]:.3e} rel_l2={step_err[1]:.3e} rel_inf={step_err[2]:.3e} median_ms={step_med:.3f} p95_ms={step_p95:.3f}"
    )
    print(
        f"rollout     shape={ref_rollout.shape} max_abs={roll_err[0]:.3e} rel_l2={roll_err[1]:.3e} rel_inf={roll_err[2]:.3e} median_ms={roll_med:.3f} p95_ms={roll_p95:.3f}"
    )


if __name__ == "__main__":
    main()
