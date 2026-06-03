"""Create a copy of the EAP-IG attribution importance file with L0 zeroed.

Zeroing L0 rows pushes those heads to the bottom of the rank ordering used
by ablate_systematic.py, effectively excluding them from any top-K selection.
"""
import os
import torch

SRC = ("/cluster/projects/nn12068k/haaklau/llm-training-experiments/results/"
       "reasoning_head_analysis/identification/qwen2.5_32b_instruct/"
       "eap_ig/aime_seed42_filtered/head_importance.pt")
DST_DIR = ("/cluster/projects/nn12068k/haaklau/llm-training-experiments/results/"
           "reasoning_head_analysis/identification/qwen2.5_32b_instruct/"
           "eap_ig_attribution_no_l0")
DST = os.path.join(DST_DIR, "head_importance.pt")

os.makedirs(DST_DIR, exist_ok=True)
d = torch.load(SRC, map_location="cpu", weights_only=False)
scores = d["head_scores"].clone()
n_l0_nonzero = int((scores[0] > 0).sum())
scores[0] = 0.0
d["head_scores"] = scores
d["active_heads"] = [(l, h) for (l, h) in d.get("active_heads", []) if l != 0]
if "top20_heads" in d:
    d["top20_heads"] = [(l, h) for (l, h) in d["top20_heads"] if l != 0]
d["config"] = dict(d.get("config", {}))
d["config"]["l0_excluded"] = True
d["config"]["description"] = ("EAP-IG attribution scores from "
                              "aime_seed42_filtered with layer-0 heads zeroed.")
torch.save(d, DST)
print(f"Wrote {DST}")
print(f"Zeroed {n_l0_nonzero} L0 head scores; nonzero remaining: {int((scores > 0).sum())}")

# Show new top-15
flat = scores.flatten()
n_h = scores.shape[1]
top = torch.argsort(flat, descending=True)[:15]
print("New top-15:")
for i in top:
    l, h = int(i // n_h), int(i % n_h)
    print(f"  L{l}.H{h}  score={float(flat[i]):.3f}")
