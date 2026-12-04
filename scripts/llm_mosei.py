"""Cross-lingual LLM transfer experiment: measured facial action tokens on CMU-MOSEI (English).

Backbone: Qwen3-VL-4B-Instruct language model (vision tower dropped), LoRA r=16 on q/k/v/o projections.
Input:
  --variant text : "Judge the speaker's sentiment from negative to positive.\nUtterance: {text}\nSentiment:"
  --variant au   : "Judge the speaker's sentiment from negative to positive.\nUtterance: {text}\nFace:" + [8 measured face tokens] + "\nSentiment:"
The 8 face tokens use the exact same 33-d Py-Feat measurements as CH-SIMS v2 (20 AU + face flag + 7 emotions + 5 EMFACS products).
Recipe matches CH-SIMS v2 LLM runs: 5 epochs, effective batch 16, L1 loss, AdamW (LoRA 1e-4, new modules 1e-3), 10% linear warmup,
early stopping on valid MAE (patience 2), bf16. Per-epoch checkpointing enables safe resume if interrupted or OOM.

Usage:
  MSA_DATA=outputs/mosei MSA_DATASET=mosei python llm_mosei.py --variant text --seed 1
  MSA_DATA=outputs/mosei MSA_DATASET=mosei python llm_mosei.py --variant au --seed 1
  LLM_SMOKE=64 MSA_DATA=outputs/mosei MSA_DATASET=mosei python llm_mosei.py --variant au --seed 1
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer, get_linear_schedule_with_warmup

from au_soft import NF
from au_soft2 import extra_inputs, flags
from train_bert import FULL, metrics

MDIR = os.path.expanduser(os.environ.get("LLM_DIR", "~/work/msa-pilot/models/Qwen3-VL-4B-Instruct"))
OUT = os.path.join(FULL, os.environ.get("LLM_OUT", "llm_pilot"))
CKPT_DIR = os.path.join(OUT, "ckpt")
AC = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
PROMPT = "Judge the speaker's sentiment from negative to positive.\nUtterance: "
MID = "\nFace:"
SUF = "\nSentiment:"
MAX_PRE_LEN = int(os.environ.get("LLM_MAX_LEN", 240))


class Net(nn.Module):
    def __init__(self, lm, emb, d_frame, use_face, emb_norm):
        super().__init__()
        self.lm, self.emb, self.use_face = lm, emb, use_face
        d = emb.embedding_dim
        if use_face:
            self.proj = nn.Sequential(nn.Linear(d_frame, d), nn.LayerNorm(d))
            self.fpos = nn.Parameter(torch.zeros(NF, d))
            nn.init.normal_(self.fpos, std=0.02)
            self.scale = nn.Parameter(torch.tensor(emb_norm / d ** 0.5))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.1), nn.Linear(d, 1))

    def forward(self, pre_ids, pre_att, mid_ids, suf_ids, frames):
        B = pre_ids.size(0)
        parts, masks = [self.emb(pre_ids)], [pre_att]
        if self.use_face:
            if mid_ids is not None and mid_ids.numel() > 0:
                parts.append(self.emb(mid_ids).unsqueeze(0).expand(B, -1, -1))
                masks.append(torch.ones(B, mid_ids.size(0), dtype=pre_att.dtype, device=pre_att.device))
            soft = ((self.proj(frames) + self.fpos) * self.scale).to(parts[0].dtype)
            parts.append(soft)
            masks.append(torch.ones(B, NF, dtype=pre_att.dtype, device=pre_att.device))
        parts.append(self.emb(suf_ids).unsqueeze(0).expand(B, -1, -1))
        masks.append(torch.ones(B, suf_ids.size(0), dtype=pre_att.dtype, device=pre_att.device))
        h = self.lm(inputs_embeds=torch.cat(parts, 1), attention_mask=torch.cat(masks, 1)).last_hidden_state[:, -1]
        return self.head(h.float()).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["text", "au"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    tag = f"{a.variant}_seed{a.seed}"
    out_json = os.path.join(OUT, tag + ".json")
    ckpt_path = os.path.join(CKPT_DIR, tag + ".pt")
    smoke = int(os.environ.get("LLM_SMOKE", 0))
    if os.path.exists(out_json) and not smoke:
        print("exists", tag, flush=True)
        return

    eff_bs = 16
    bs = min(int(os.environ.get("LLM_BS", 8)), 8)  # MOSEI English clips OOM at bs=16 on 24GB 3090; cap at 8 (accum=2 -> eff_bs=16)
    assert eff_bs % bs == 0, f"LLM_BS ({bs}) must divide {eff_bs}"
    accum = eff_bs // bs

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    df = pd.read_csv(os.path.join(FULL, "clips.csv"), dtype={"video_id": str, "clip_id": str})
    fr, _ = extra_inputs(df, flags("soft_emo"))
    FR = torch.from_numpy(np.array(fr, dtype=np.float32, copy=True))
    Y = torch.tensor(df.label.values, dtype=torch.float32)
    sp = {s: df.index[df.split == s].values for s in ("train", "valid", "test")}
    if smoke:
        sp = {k: v[:smoke] for k, v in sp.items()}

    tok = AutoTokenizer.from_pretrained(MDIR)
    tok.padding_side = "left"
    use_face = a.variant == "au"
    pre = [PROMPT + ("" if pd.isna(t) else str(t)) for t in df.text]
    mid_ids = torch.tensor(tok(MID, add_special_tokens=False).input_ids, dtype=torch.long).cuda() if use_face else None
    suf_ids = torch.tensor(tok(SUF, add_special_tokens=False).input_ids, dtype=torch.long).cuda()

    full = AutoModelForImageTextToText.from_pretrained(MDIR, dtype=torch.bfloat16, device_map="cuda")
    lm = full.model.language_model
    emb = lm.embed_tokens
    del full.model.visual, full.lm_head
    torch.cuda.empty_cache()
    for p in lm.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        emb_norm = emb.weight[:20000].float().norm(dim=-1).mean().item()

    lm = get_peft_model(
        lm,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    model = Net(lm, emb, fr.shape[-1], use_face, emb_norm).cuda()
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    new = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    print(
        f"[{tag}] MOSEI n_train={len(sp['train'])} bs={bs}x{accum}={eff_bs} | "
        f"trainable: lora {sum(p.numel() for p in lora)/1e6:.1f}M, new {sum(p.numel() for p in new)/1e6:.2f}M; emb_norm={emb_norm:.3f}",
        flush=True,
    )

    opt = torch.optim.AdamW([{"params": lora, "lr": 1e-4}, {"params": new, "lr": 1e-3}], weight_decay=0.01)
    steps_per_ep = (len(sp["train"]) + eff_bs - 1) // eff_bs
    total_steps = steps_per_ep * a.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    gen = torch.Generator().manual_seed(a.seed)

    def batch(idx, zero_face=False):
        x = tok([pre[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAX_PRE_LEN)
        f = torch.zeros(len(idx), *FR.shape[1:]) if zero_face else FR[idx]
        return x.input_ids.cuda(), x.attention_mask.cuda(), mid_ids, suf_ids, f.cuda()

    @torch.no_grad()
    def predict(idx, zero_face=False):
        model.eval()
        out = []
        eval_bs = min(32, max(8, bs * 2))
        for i in range(0, len(idx), eval_bs):
            with AC():
                out.append(model(*batch(idx[i:i + eval_bs], zero_face)).float().cpu())
        model.train()
        return torch.cat(out).numpy()

    train_keys = [n for n, p in model.named_parameters() if p.requires_grad]
    start_ep, best, best_ep, hist, state, elapsed = 0, 1e9, -1, [], None, 0.0
    if os.path.exists(ckpt_path) and not smoke:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"])
        gen.set_state(ck["gen"])
        start_ep = ck["next_ep"]
        best, best_ep, hist, state, elapsed = ck["best"], ck["best_ep"], ck["hist"], ck["best_state"], ck["elapsed"]
        print(f"[{tag}] resumed from ep{start_ep} (best_ep={best_ep}, best_mae={best:.4f}, elapsed={elapsed:.0f}s)", flush=True)

    t0 = time.time()
    for ep in range(start_ep, a.epochs):
        perm = sp["train"][torch.randperm(len(sp["train"]), generator=gen).numpy()]
        opt.zero_grad(set_to_none=True)
        for step_i, i in enumerate(range(0, len(perm), bs), 1):
            j = perm[i:i + bs]
            with AC():
                y = model(*batch(j))
            loss = nn.functional.l1_loss(y.float(), Y[j].cuda()) / accum
            loss.backward()
            if step_i % accum == 0 or i + bs >= len(perm):
                nn.utils.clip_grad_norm_(lora + new, 1.0)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)

        vm = metrics(df.label.values[sp["valid"]], predict(sp["valid"]))
        hist.append(vm)
        cur_elapsed = elapsed + (time.time() - t0)
        print(
            f"[{tag}] ep{ep} valid mae={vm['mae']:.4f} corr={vm['corr']:.4f} "
            f"acc2={vm['acc2']:.4f} non0={vm['acc2_non0']:.4f} acc7={vm['acc7']:.4f} ({cur_elapsed:.0f}s)",
            flush=True,
        )
        if vm["mae"] < best:
            best, best_ep = vm["mae"], ep
            sd = model.state_dict()
            state = {k: sd[k].detach().cpu().clone() for k in train_keys}

        if not smoke:
            sd_now = model.state_dict()
            torch.save(
                {
                    "model": {k: sd_now[k].detach().cpu().clone() for k in train_keys},
                    "opt": opt.state_dict(),
                    "sch": sch.state_dict(),
                    "gen": gen.get_state(),
                    "next_ep": ep + 1,
                    "best": best,
                    "best_ep": best_ep,
                    "hist": hist,
                    "best_state": state,
                    "elapsed": cur_elapsed,
                },
                ckpt_path,
            )

        if ep - best_ep >= 2:
            break

    total_sec = round(elapsed + (time.time() - t0))
    model.load_state_dict(state, strict=False)
    te = df.iloc[sp["test"]].reset_index(drop=True)
    res = {
        "dataset": "mosei",
        "variant": a.variant,
        "seed": a.seed,
        "bs": bs,
        "eff_bs": eff_bs,
        "best_epoch": best_ep,
        "sec": total_sec,
        "valid": hist[best_ep],
        "test": {},
    }
    preds = te[["key", "label"]].copy()
    for c in (["full", "noV"] if use_face else ["full"]):
        p = predict(sp["test"], zero_face=(c == "noV"))
        preds["pred_" + c] = p
        res["test"][c] = metrics(te.label, p)
        m_ = res["test"][c]
        print(
            f"[{tag}] {c:4s} test acc2={m_['acc2']:.4f} non0={m_['acc2_non0']:.4f} "
            f"acc7={m_['acc7']:.4f} mae={m_['mae']:.4f} corr={m_['corr']:.4f}",
            flush=True,
        )

    if not smoke:
        with open(out_json, "w") as fh:
            json.dump(res, fh, indent=1)
        preds.to_csv(os.path.join(OUT, tag + "_test_pred.csv"), index=False)
        va = df.iloc[sp["valid"]]
        pd.DataFrame({"key": va.key.values, "label": va.label.values, "pred_full": predict(sp["valid"])}).to_csv(
            os.path.join(OUT, tag + "_valid_pred.csv"), index=False
        )
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)


if __name__ == "__main__":
    main()
