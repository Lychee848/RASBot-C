#!/usr/bin/env python3
"""Workload-level detector DERIVED from the Qwen3-training first scene
(2026-12-14, device2, step4, Functional.linear.24.backward.output.1).

Why workload-level (documented derivation, see
knowledge_base/field_reports/qwen3_first_scene_20261214.md):
  * first scene in real Qwen3 training: o_proj grad_W MatMulV2 kernel
    ("4096,2048;4096,1024" bf16 ND), 128 bad elems 100% col==13 mod16,
    B operand (grad_out) carried 14 natural zeros at (k==2, j==13) hot spots.
  * op-level synthetic repro (same geometry/layout/dtype/16 directed zeros)
    -> 0/200; module-level nn.Linear repro (IDENTICAL kernel dispatch,
    verified by msprof) + directed zeros at k in {0,2,13,15} -> 0/100 each,
    with hot bookends (canonical min_c16 14/200, 6/100, 3/100) in-session.
  * conclusion: firing requires the real workload execution context
    (mixed kernel stream / working set), consistent with the documented
    working-set gating of the lane-13 fault. The training task itself is
    the minimal known-firing configuration.

Detector: run the same fixed-seed mini-Qwen3 training K times; compare final
weights pairwise (bitwise). Healthy card: all runs bit-identical (CE-reduction
noise affects only the printed loss scalar, NOT grads/weights). Faulty card:
a grad_W corruption event in any run diverges its weight trajectory.
Observed rate (2026-12-14): ~1-2 events per 12-step run; 3/3 runs fired
(md5-scan run step8 x2 events, narrow-dump run step4 x1, col13-fingerprinted).

Usage:
  python repro_qwen3_gradw_workload.py --device 2 --steps 12 --runs 2
  python repro_qwen3_gradw_workload.py --device 0 --steps 12 --runs 2  # control
"""
import argparse
import hashlib
import json

import torch
import torch_npu  # noqa: F401
from transformers import Qwen3Config, Qwen3ForCausalLM

HIDDEN, INTER, LAYERS, HEADS, KV, VOCAB, SEQ, BATCH = 1024, 3072, 4, 16, 8, 32768, 1024, 4


def run_once(device, steps):
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER,
                      num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                      num_key_value_heads=KV, max_position_embeddings=SEQ,
                      attention_dropout=0.0, attn_implementation="eager",
                      tie_word_embeddings=False)
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16).to(device)
    g = torch.Generator().manual_seed(1234)
    ids = torch.randint(0, VOCAB, (BATCH, SEQ), generator=g).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for _ in range(steps):
        opt.zero_grad()
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        opt.step()
    h = hashlib.md5()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().cpu().view(torch.int16).numpy().tobytes())
    return h.hexdigest(), out.loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=2)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)

    digests = []
    for i in range(args.runs):
        d, loss = run_once(device, args.steps)
        digests.append(d)
        print(json.dumps(dict(run=i, weights_md5=d, final_loss=loss)), flush=True)
    agree = len(set(digests)) == 1
    verdict = "CLEAN (all runs bit-identical)" if agree else \
              "FAULT FIRED (run-to-run weight divergence)"
    print(json.dumps(dict(device=args.device, runs=args.runs, agree=agree,
                          verdict=verdict)))


if __name__ == "__main__":
    main()
