"""End-to-end pipeline runner: one YAML config per tag model (mn10, mn20, E-PANNs ...), one command per step.

  python -m mealaudio run    --config configs/pipelines/mn10.yaml all            # every enabled step, skipping finished ones
  python -m mealaudio run    --config configs/pipelines/mn10.yaml series train_episode --force
  python -m mealaudio run    --config configs/pipelines/epanns.yaml all --dry_run   # print the commands only
  python -m mealaudio status --config configs/pipelines/mn10.yaml                 # what exists, what is missing
  python -m mealaudio steps                                                       # list the steps

Steps (in order). Each one calls an ordinary module (`python -m mealaudio.<...>`), so every step can also be run by hand;
the runner prints the exact command and keeps a log per step in logs/<name>/<step>.log.

  manifests       tags.prepare_manifests (+ tags.add_datasets)       -> manifests.dir/{train,val,eval}.jsonl     [needs dataset dirs]
  train_tags      tags.train (EfficientAT head) | epanns.train_head   -> model.checkpoint                          [GPU]
  export          export.export_onnx --tags_only | epanns.export_onnx -> export.dir/tags_fp32.onnx + deploy_config.json
  quantize        export.quantize_onnx --tags_only | epanns.quantize_onnx -> export.dir/tags_int8.onnx
  calibrate       export.eval_onnx --calibrate on the VAL manifest    -> thresholds in deploy_config.json   [only if eval_tags.calibrate_on]
  eval_tags       export.eval_onnx on the eval manifest (fp32 vs int8) -> export.dir/eval_tags.json
  bench           export.bench_onnx (CPU latency on this machine)     [not part of 'all']
  series          episode.extract_series                              -> episode.series_dir (resumable)
  train_episode   episode.train_episode                               -> episode.train.out_dir/meal_model.json (the app asset)
  compare         episode.compare_models                              -> episode.compare.out_dir/results.json  [if configured]
  level_baseline  episode.level_baseline (loudness-only baseline)     [if configured]

A step is skipped when its output already exists (use --force to redo it). Changing the tag model means: new export dir
and new series dir (extract_series refuses to mix graphs in one folder).
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = ["manifests", "train_tags", "export", "quantize", "calibrate", "eval_tags", "bench", "series", "train_episode",
         "compare", "level_baseline"]
NOT_IN_ALL = {"bench"}


# ----------------------------------------------------------------------------------------------- helpers
def flags(d: dict) -> list:
    """{'k': 3, 'flag': True, 'off': False, 'none': None, 'lst': [a, b]} -> ['--k', '3', '--flag', '--lst', 'a', 'b']"""
    out = []
    for k, v in (d or {}).items():
        if v is None or v is False:
            continue
        if v is True:
            out.append(f"--{k}")
        elif isinstance(v, (list, tuple)):
            if v:
                out += [f"--{k}", *[str(x) for x in v]]
        else:
            out += [f"--{k}", str(v)]
    return out


def p(path):
    """Config paths are relative to the project root."""
    return None if path is None else (path if os.path.isabs(path) else os.path.join(ROOT, path))


def exists(path):
    return path is not None and os.path.exists(p(path))


def set_in(cfg, dotted, value):
    d = cfg
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for it in overrides:
        k, v = it.split("=", 1)
        set_in(cfg, k, yaml.safe_load(v))
    cfg.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    for sec in ("model", "manifests", "export", "quantize", "eval_tags", "episode"):
        cfg.setdefault(sec, {})
    return cfg


def kind(cfg):
    k = cfg["model"].get("kind", "efficientat")
    assert k in ("efficientat", "epanns"), f"model.kind must be efficientat or epanns, not {k}"
    return k


def epanns_model_args(m):
    return flags({"impl": m.get("impl", "builtin"), "ckpt": m.get("ckpt"), "ckpt_key": m.get("ckpt_key"),
                  "repo_dir": m.get("repo_dir"), "model_import": m.get("model_import"),
                  "ctor_json": json.dumps(m["ctor"]) if m.get("ctor") else None})


# ----------------------------------------------------------------------------------------------- step planning
class Skip(Exception):
    pass


def plan(step, cfg):
    """-> (module, args, done_marker_path). Raises Skip(reason) when the step does not apply to this config."""
    M, E, Q, V, EP = cfg["model"], cfg["export"], cfg["quantize"], cfg["eval_tags"], cfg["episode"]
    K, exp = kind(cfg), E.get("dir")
    if step == "manifests":
        Mf = cfg["manifests"]
        src = {k: Mf.get(k) for k in ("audioset_dir", "meal_dir", "meal_audio_root")}
        if not (src["audioset_dir"] or src["meal_dir"]):
            raise Skip("no manifests.audioset_dir / meal_dir configured (existing manifests are used)")
        args = flags({"classes": cfg["classes"], "out": Mf["dir"], **src, **Mf.get("extra_args", {})})
        cmds = [("mealaudio.tags.prepare_manifests", args)]
        if Mf.get("fsd50k_dir") or Mf.get("esc50_dir"):
            cmds.append(("mealaudio.tags.add_datasets", flags({"classes": cfg["classes"], "manifest_dir": Mf["dir"],
                                                               "fsd50k_dir": Mf.get("fsd50k_dir"), "esc50_dir": Mf.get("esc50_dir"),
                                                               "fsd_neg_ratio": Mf.get("fsd_neg_ratio")})))
        return cmds, os.path.join(Mf["dir"], "train.jsonl")
    if step == "train_tags":
        if K == "efficientat":
            ck = M["checkpoint"]
            sets = [f"out_dir={os.path.dirname(ck)}", f"classes_file={cfg['classes']}", f"data.manifest_dir={cfg['manifests']['dir']}"]
            return [("mealaudio.tags.train", ["--config", M["train_config"], "--set", *sets, *M.get("train_overrides", [])])], ck
        H = M.get("head") or {}
        if not H.get("enabled"):
            raise Skip("E-PANNs uses the pretrained AudioSet rows (model.head.enabled: false)")
        args = epanns_model_args(M) + flags({"classes": cfg["classes"], "manifest_dir": cfg["manifests"]["dir"],
                                             **{k: v for k, v in H.items() if k != "enabled"}})
        return [("mealaudio.epanns.train_head", args)], os.path.join(H["out_dir"], "head.pt")
    if step == "export":
        if K == "efficientat":
            args = flags({"tags_only": True, "tag_ckpt": M["checkpoint"], "out_dir": exp, "win_s": E.get("win_s", 3.0),
                          "hop_s": E.get("hop_s", 1.0), "opset": E.get("opset")})
            return [("mealaudio.export.export_onnx", args)], os.path.join(exp, "tags_fp32.onnx")
        H = M.get("head") or {}
        args = epanns_model_args(M) + flags({"classes": cfg["classes"], "out_dir": exp, "win_s": E.get("win_s", 3.0),
                                             "hop_s": E.get("hop_s", 1.0), "opset": E.get("opset"),
                                             "dynamic_batch": E.get("dynamic_batch", False),
                                             "head_ckpt": os.path.join(H["out_dir"], "head.pt") if H.get("enabled") else None})
        return [("mealaudio.epanns.export_onnx", args)], os.path.join(exp, "tags_fp32.onnx")
    if step == "quantize":
        if Q.get("enabled", True) is False:
            raise Skip("quantize.enabled: false")
        common = {"calib_list": Q.get("calib_list"), "sessions": Q.get("sessions"), "n_calib": Q.get("n_calib"), "method": Q.get("method")}
        if K == "efficientat":
            args = flags({"tags_only": True, "out_dir": exp, "tag_ckpt": M["checkpoint"], "win_s": E.get("win_s", 3.0), **common})
            return [("mealaudio.export.quantize_onnx", args)], os.path.join(exp, "tags_int8.onnx")
        return [("mealaudio.epanns.quantize_onnx", flags({"export_dir": exp, **common}))], os.path.join(exp, "tags_int8.onnx")
    if step == "calibrate":
        if not V.get("calibrate_on"):
            raise Skip("eval_tags.calibrate_on not set (thresholds come from training)")
        args = flags({"export_dir": exp, "precision": "fp32", "manifest": V["calibrate_on"], "hop_s": V.get("hop_s", 1.5), "calibrate": True})
        return [("mealaudio.export.eval_onnx", args)], os.path.join(exp, ".done_calibrate.json")
    if step == "eval_tags":
        if not V.get("manifest"):
            raise Skip("eval_tags.manifest not set")
        out = os.path.join(exp, "eval_tags.json")
        args = flags({"export_dir": exp, "precision": V.get("precision", "both"), "manifest": V["manifest"],
                      "hop_s": V.get("hop_s", 1.5), "max_clips": V.get("max_clips"), "threads": V.get("threads"), "out_json": out})
        return [("mealaudio.export.eval_onnx", args)], out
    if step == "bench":
        return [("mealaudio.export.bench_onnx", flags({"export_dir": exp, "threads": cfg.get("bench", {}).get("threads", [1, 2, 4])}))], None
    if step == "series":
        args = flags({"labels": EP["labels"], "export_dir": exp, "precision": EP.get("precision", "fp32"), "out_dir": EP["series_dir"],
                      "workers": EP.get("workers", 4), "threads": EP.get("threads"), "batch": EP.get("batch")})
        return [("mealaudio.episode.extract_series", args)], None             # resumable: always run (cached files are skipped)
    if step == "train_episode":
        T = dict(EP.get("train") or {})
        if not T:
            raise Skip("episode.train not configured")
        args = flags({"labels": EP["labels"], "series_dir": EP["series_dir"], "export_dir": exp, **T})
        return [("mealaudio.episode.train_episode", args)], os.path.join(T["out_dir"], "meal_model.json")
    if step == "compare":
        C = dict(EP.get("compare") or {})
        if not C:
            raise Skip("episode.compare not configured")
        args = flags({"labels": EP["labels"], "series_dir": EP["series_dir"], "export_dir": exp, **C})
        return [("mealaudio.episode.compare_models", args)], os.path.join(C["out_dir"], "results.json")
    if step == "level_baseline":
        B = dict(EP.get("level_baseline") or {})
        if not B:
            raise Skip("episode.level_baseline not configured")
        return [("mealaudio.episode.level_baseline", flags({"labels": B.pop("labels", EP["labels"]), **B}))], \
            os.path.join(B["out_dir"], ".done_level_baseline.json")
    raise ValueError(f"unknown step {step}; steps: {STEPS}")


# ----------------------------------------------------------------------------------------------- execution
def run_cmd(module, args, log_path):
    cmd = [sys.executable, "-u", "-m", module, *args]
    shown = "python -m " + " ".join(shlex.quote(c) for c in [module, *args])
    print("$ " + shown, flush=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as log:
        log.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')}\n$ {shown}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
    if proc.returncode:
        raise SystemExit(f"step failed (exit {proc.returncode}): {module}  - see {log_path}")


def cmd_run(a):
    cfg = load(a.config, a.set)
    steps = [s for s in STEPS if s not in NOT_IN_ALL] if a.steps == ["all"] else a.steps
    for s in steps:
        assert s in STEPS, f"unknown step '{s}'; steps: {STEPS} or 'all'"
    print(f"== pipeline '{cfg['name']}' ({kind(cfg)}): {' -> '.join(steps)}")
    for s in [x for x in STEPS if x in steps]:
        try:
            cmds, done = plan(s, cfg)
        except Skip as e:
            print(f"\n-- {s}: skipped ({e})")
            continue
        if done and exists(done) and not a.force:
            print(f"\n-- {s}: already done ({done}); --force to redo")
            continue
        print(f"\n-- {s}")
        if a.dry_run:
            for m, args in cmds:
                print("$ python -m " + " ".join(shlex.quote(c) for c in [m, *args]))
            continue
        t0 = time.time()
        for m, args in cmds:
            run_cmd(m, args, os.path.join(ROOT, "logs", cfg["name"], f"{s}.log"))
        if done and os.path.basename(done).startswith(".done_"):
            json.dump({"step": s, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "commands": [[m, *args] for m, args in cmds]},
                      open(p(done), "w"), indent=1)
        print(f"-- {s}: finished in {time.time() - t0:.0f} s")


def cmd_status(a):
    cfg = load(a.config, a.set)
    print(f"pipeline '{cfg['name']}' ({kind(cfg)})")
    for s in STEPS:
        try:
            _, done = plan(s, cfg)
        except Skip as e:
            print(f"  {s:15s} skipped   ({e})")
            continue
        except KeyError as e:
            print(f"  {s:15s} not configured (missing key {e})")
            continue
        if s == "series":
            sd = cfg["episode"].get("series_dir")
            n = sum(1 for f in os.listdir(p(sd)) if f.endswith(".npy")) if exists(sd) else 0
            print(f"  {s:15s} {'present' if n else 'missing':9s} {sd} ({n} series)")
        elif done is None:
            print(f"  {s:15s} on demand")
        else:
            print(f"  {s:15s} {'done' if exists(done) else 'missing':9s} {done}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mealaudio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run steps (or 'all')")
    r.add_argument("steps", nargs="+")
    for x in (r, sub.add_parser("status", help="show which outputs exist")):
        x.add_argument("--config", required=True)
        x.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. episode.train.k=8 export.dir=exports/x")
    r.add_argument("--force", action="store_true", help="redo steps whose output exists")
    r.add_argument("--dry_run", action="store_true", help="print the commands only")
    sub.add_parser("steps", help="list the steps")
    a = ap.parse_args(argv)
    if a.cmd == "steps":
        print(__doc__.split("Steps (in order).")[1].split("A step is skipped")[0])
    else:
        a.config = os.path.abspath(a.config)
        {"run": cmd_run, "status": cmd_status}[a.cmd](a)
