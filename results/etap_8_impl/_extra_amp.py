import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.snan.run_directpoi import _make_net, _cue
out = {}
for a in (16, 18):
    net = _make_net(a)
    r = _cue(net, "X", gamma=2.0, amp=a)
    out[f"a_{a}"] = {"amp": a, "mean_exc": round(r["mean_exc"],3),
        "mean_inh": round(r["mean_inh"],3), "n_active": r["n_active"],
        "ca_max": round(r["ca_max"],5),
        "a_astro_mean": round(float(r["a_pd"].mean()),5)}
    print(f"a={a}: exc={r['mean_exc']:.2f} inh={r['mean_inh']:.2f} n_act={r['n_active']} ca_max={r['ca_max']:.3f}", file=sys.stderr)
jp = Path(__file__).resolve().parents[2] / "results" / "etap_8_impl" / "etap_8_impl.json"
d = json.load(open(jp, encoding="utf-8"))
d["directpoi"]["phase0a_extra_16_18"] = out
json.dump(d, open(jp,"w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("EXTRA DONE", file=sys.stderr)
