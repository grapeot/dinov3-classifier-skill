"""Static HTML workbench for inspecting datasets and comparing classifiers."""

from __future__ import annotations

import hashlib
import html
import json
import math
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image


def parse_named_specs(specs: list[str] | None, value_type=str) -> dict[str, object]:
    """Parse repeatable NAME=VALUE CLI specifications."""
    parsed = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"expected NAME=VALUE, got: {spec}")
        name, value = spec.split("=", 1)
        if not name or not value or name in parsed:
            raise ValueError(f"invalid or duplicate named specification: {spec}")
        parsed[name] = value_type(value)
    return parsed


def parse_named_multi_specs(specs: list[str] | None) -> dict[str, list[str]]:
    """Parse repeatable NAME=VALUE specs while retaining duplicate names."""
    parsed: dict[str, list[str]] = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"expected NAME=VALUE, got: {spec}")
        name, value = spec.split("=", 1)
        if not name or not value:
            raise ValueError(f"invalid named specification: {spec}")
        parsed.setdefault(name, []).append(value)
    return parsed


def _load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_scores(path: str | Path) -> tuple[list[str], np.ndarray, dict[str, str]]:
    data = np.load(path, allow_pickle=True)
    paths = [str(value) for value in data["paths"]]
    probs = np.asarray(data["probs"], dtype=float)
    if probs.ndim != 1 or len(paths) != len(probs) or len(paths) != len(set(paths)):
        raise ValueError(f"score artifact has invalid or duplicate paths: {path}")
    if not np.all(np.isfinite(probs)) or np.any((probs < 0) | (probs > 1)):
        raise ValueError(f"score probabilities must be finite values in [0, 1]: {path}")
    metadata = {
        key: str(data[key].item())
        for key in ("classifier_sha256", "universe_sha256")
        if key in data.files
    }
    return paths, probs, metadata


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audit_by_image(paths: str | Path | list[str] | None) -> dict[str, dict]:
    if not paths:
        return {}
    paths = [paths] if isinstance(paths, (str, Path)) else paths
    merged = {}
    for path in paths:
        merged.update({record["image"]: record for record in _load_jsonl(path)})
    return merged


def _asset_for(image_path: str, output_dir: Path) -> str:
    source = Path(image_path)
    if not source.is_file():
        raise ValueError(f"workbench image does not exist: {source}")
    stat = source.stat()
    digest = hashlib.sha1(f"{source.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:16]
    relative = Path("assets") / f"{digest}.jpg"
    target = output_dir / relative
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as image:
            image = image.convert("RGB")
            image.thumbnail((1280, 960))
            image.save(target, "JPEG", quality=88, optimize=True)
    return relative.as_posix()


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


def _display_path(value: str) -> str:
    return Path(value).name


def _validate_thresholds(thresholds: dict[str, float], names: set[str]) -> None:
    if set(thresholds) != names:
        raise ValueError(f"threshold names must match exactly: expected {sorted(names)}, got {sorted(thresholds)}")
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in thresholds.values()):
        raise ValueError("thresholds must be finite values in [0, 1]")


def _private_queue_dir(output_dir: Path) -> Path:
    target = output_dir.parent / f"{output_dir.name}_private"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _base_css() -> str:
    return """
:root { color-scheme: dark; --bg:#101311; --panel:#191d1a; --line:#313932; --text:#edf1e8;
  --muted:#a5afa3; --lime:#b8ef68; --amber:#ffca64; --coral:#ff786d; --cyan:#75d8d1; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font-family:Inter,ui-sans-serif,system-ui,sans-serif; }
header { padding:38px clamp(18px,5vw,72px) 28px; border-bottom:1px solid var(--line);
  background:radial-gradient(circle at 80% 0,#253123 0,transparent 42%); }
.eyebrow,.mono { font:600 12px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace; letter-spacing:.08em; text-transform:uppercase; }
h1 { max-width:1000px; margin:8px 0 10px; font-size:clamp(34px,6vw,72px); line-height:.94; letter-spacing:-.055em; }
.lede { max-width:820px; color:var(--muted); font-size:17px; line-height:1.55; }
nav { display:flex; gap:9px; margin-top:20px; flex-wrap:wrap; }
nav a,.filter { color:var(--text); background:#202720; border:1px solid var(--line); border-radius:999px; min-height:44px; padding:10px 14px; text-decoration:none; cursor:pointer; }
nav a:hover,.filter:hover,.filter.active { border-color:var(--lime); color:var(--lime); }
main { padding:24px clamp(14px,4vw,56px) 64px; }
.metrics { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:0 0 28px; }
.metric { border:1px solid var(--line); background:var(--panel); padding:16px; min-height:92px; }
.metric strong { display:block; font-size:30px; letter-spacing:-.04em; }
.metric span { color:var(--muted); font-size:12px; }
.section-head { display:flex; justify-content:space-between; gap:20px; align-items:end; margin:44px 0 14px; }
.section-head h2 { margin:0; font-size:clamp(25px,4vw,44px); letter-spacing:-.035em; }
.section-head p { max-width:620px; color:var(--muted); margin:0; }
.filters { display:flex; gap:8px; flex-wrap:wrap; margin:14px 0 20px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:14px; }
.case { overflow:hidden; background:var(--panel); border:1px solid var(--line); border-radius:3px; }
.case.error { border-color:var(--coral); }
.case.win-a { border-left:4px solid var(--amber); }
.case.win-b { border-left:4px solid var(--cyan); }
.case img { width:100%; aspect-ratio:16/9; object-fit:cover; display:block; background:#060706; }
.body { padding:13px; }
.row { display:flex; justify-content:space-between; gap:10px; align-items:center; margin:6px 0; }
.badge { font:700 11px/1 ui-monospace,SFMono-Regular,Menlo,monospace; border:1px solid var(--line); padding:5px 7px; border-radius:999px; }
.yes { color:var(--lime); } .no { color:var(--coral); } .unknown { color:var(--muted); }
.prob { height:7px; background:#282e29; margin:10px 0; overflow:hidden; }
.prob i { display:block; height:100%; background:linear-gradient(90deg,var(--cyan),var(--lime)); }
.reason { min-height:38px; color:var(--muted); font-size:12px; line-height:1.45; }
.path { color:#717b72; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-size:10px; }
.empty { border:1px dashed var(--line); color:var(--muted); padding:28px; text-align:center; margin-bottom:14px; }
.hidden { display:none !important; }
footer { color:var(--muted); border-top:1px solid var(--line); padding:24px clamp(18px,5vw,72px) 48px; font-size:12px; }
@media (max-width:620px) { header { padding-top:26px; } main { padding-inline:10px; } .grid { grid-template-columns:1fr; }
  .section-head { display:block; } .section-head p { margin-top:8px; } }
"""


def _page(title: str, subtitle: str, content: str) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)}</title><style>{_base_css()}</style></head>
<body><header><div class="eyebrow">DINOv3 / mini computer vision workbench</div><h1>{_e(title)}</h1>
<div class="lede">{_e(subtitle)}</div><nav><a href="dataset.html">Dataset boundary</a><a href="models.html">Model disagreement</a></nav></header>
<main>{content}</main><footer>Generated {generated}. Static bundle; images are optimized copies. Visual audit is evidence, not infallible ground truth.</footer>
<script>
document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>{{
 const root=button.closest('[data-filter-root]')||document; const value=button.dataset.filter;
 root.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('active',x===button));
 let visible=0; root.querySelectorAll('.case').forEach(card=>{{ const show=value==='all'||card.dataset.tags.split(' ').includes(value); card.classList.toggle('hidden',!show); visible+=show?1:0; }});
 const empty=root.querySelector('.empty'); if(empty) empty.classList.toggle('hidden',visible!==0);
}}));
</script></body></html>"""


def _write_index(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "index.html").write_text(
        _page(
            "Vision workbench",
            "Inspect label boundaries and compare model disagreements without opening notebooks.",
            '<div class="metrics"><a class="metric" href="dataset.html"><strong>01</strong><span>Dataset boundary</span></a>'
            '<a class="metric" href="models.html"><strong>02</strong><span>Model disagreement</span></a></div>',
        ),
        encoding="utf-8",
    )


def generate_dataset_workbench(
    datasets: dict[str, str],
    scores: dict[str, str],
    output_dir: str | Path,
    audits: dict[str, str | list[str]] | None = None,
    thresholds: dict[str, float] | None = None,
    count: int = 20,
    title: str = "Dataset boundary review",
) -> Path:
    """Generate a page showing each dataset's most confusing labeled samples."""
    if set(datasets) != set(scores):
        raise ValueError("dataset and score names must match exactly")
    if count < 1:
        raise ValueError("dataset visualization count must be positive")
    audits = audits or {}
    thresholds = thresholds or {}
    _validate_thresholds(thresholds, set(datasets))
    unknown_audits = set(audits) - set(datasets)
    if unknown_audits:
        raise ValueError(f"audit names do not match datasets: {sorted(unknown_audits)}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    sections = []
    total_selected = 0
    case_records = []

    for name, manifest_path in datasets.items():
        records = _load_jsonl(manifest_path)
        score_paths, probabilities, _ = _load_scores(scores[name])
        probability_by_path = dict(zip(score_paths, probabilities))
        missing = [record["image"] for record in records if record["image"] not in probability_by_path]
        if missing:
            raise ValueError(f"{name}: {len(missing)} dataset images missing from scores")
        threshold = thresholds[name]
        ranked = sorted(records, key=lambda record: abs(probability_by_path[record["image"]] - threshold))
        selected = []
        for record in ranked:
            canonical_image = str(Path(record["image"]).resolve())
            if canonical_image in seen:
                continue
            selected.append(record)
            seen.add(canonical_image)
            if len(selected) == count:
                break
        audit_map = _audit_by_image(audits.get(name))
        cards = []
        errors = 0
        for rank, record in enumerate(selected, 1):
            image_path = record["image"]
            probability = float(probability_by_path[image_path])
            prediction = "yes" if probability >= threshold else "no"
            label = record.get("label", "unknown")
            audit = audit_map.get(image_path, {})
            vision = audit.get("vision_label", audit.get("label", "not audited"))
            agreement = audit.get("agree")
            if agreement not in {"yes", "no"} and vision in {"yes", "no"} and label in {"yes", "no"}:
                agreement = "yes" if vision == label else "no"
            is_error = agreement == "no"
            errors += int(is_error)
            tag_label = label if label in {"yes", "no"} else "unknown"
            tags = [tag_label, "error" if is_error else "agree" if agreement == "yes" else "unaudited"]
            asset = _asset_for(image_path, output_dir)
            case_records.append({
                "dataset": name,
                "image": image_path,
                "label": label,
                "probability": probability,
                "prediction": prediction,
                "threshold": threshold,
                "vision_label": audit.get("vision_label"),
                "agree": agreement,
                "reason": audit.get("reason"),
            })
            cards.append(f"""<article class="case {'error' if is_error else ''}" data-tags="{' '.join(tags)}">
<a href="{_e(asset)}" target="_blank"><img loading="lazy" src="{_e(asset)}" alt="{_e(name)} case {rank}"></a>
<div class="body"><div class="row"><span class="mono">#{rank:02d} / {_e(name)}</span><span class="badge {_e(label)}">label {_e(label)}</span></div>
<div class="row"><span>model probability</span><strong>{probability:.4f}</strong></div><div class="prob"><i style="width:{probability*100:.2f}%"></i></div>
<div class="row"><span>prediction {_e(prediction)}</span><span class="badge {_e(vision if vision in {'yes','no'} else 'unknown')}">audit {_e(vision)}</span></div>
<p class="reason">{_e(audit.get('reason','No independent visual audit attached.'))}</p><div class="path mono">{_e(_display_path(image_path))}</div></div></article>""")
        positives = sum(record.get("label") == "yes" for record in records)
        total_selected += len(selected)
        sections.append(f"""<section data-filter-root><div class="section-head"><div><div class="eyebrow">{_e(name)}</div><h2>{len(selected)} hardest labels</h2></div>
<p>Selected by distance to threshold {threshold:g}. Dataset: {len(records)} images, {positives} positive, {len(records)-positives} negative. Cross-section duplicates are omitted.</p></div>
<div class="metrics"><div class="metric"><strong>{len(records)}</strong><span>dataset images</span></div><div class="metric"><strong>{errors}</strong><span>audited label conflicts</span></div>
<div class="metric"><strong>{threshold:g}</strong><span>decision threshold</span></div></div>
<div class="filters"><button class="filter active" data-filter="all">All</button><button class="filter" data-filter="yes">Positive labels</button><button class="filter" data-filter="no">Negative labels</button><button class="filter" data-filter="error">Audit conflicts</button></div>
<div class="empty hidden">No cases match this filter.</div><div class="grid">{''.join(cards)}</div></section>""")

    content = f'<div class="metrics"><div class="metric"><strong>{len(datasets)}</strong><span>datasets compared</span></div><div class="metric"><strong>{total_selected}</strong><span>unique boundary cases</span></div></div>{"".join(sections)}'
    target = output_dir / "dataset.html"
    target.write_text(_page(title, "The samples nearest each model decision boundary, with dataset labels and optional independent visual audit.", content), encoding="utf-8")
    stale_queue = output_dir / "dataset_cases.jsonl"
    stale_queue.unlink(missing_ok=True)
    with open(_private_queue_dir(output_dir) / "dataset_cases.jsonl", "w", encoding="utf-8") as f:
        for record in case_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _write_index(output_dir)
    return target


def generate_model_workbench(
    models: dict[str, str],
    output_dir: str | Path,
    labels: dict[str, str] | None = None,
    audit_paths: str | list[str] | None = None,
    thresholds: dict[str, float] | None = None,
    count: int = 0,
    title: str = "Model disagreement review",
) -> Path:
    """Generate a page for the largest prediction disagreements between two models."""
    if len(models) != 2:
        raise ValueError("model visualization currently requires exactly two NAME=SCORES inputs")
    thresholds = thresholds or {}
    _validate_thresholds(thresholds, set(models))
    if count < 0:
        raise ValueError("model visualization count cannot be negative")
    labels = labels or {}
    names = list(models)
    paths_a, probs_a, metadata_a = _load_scores(models[names[0]])
    paths_b, probs_b, metadata_b = _load_scores(models[names[1]])
    if paths_a != paths_b:
        raise ValueError("model score artifacts must contain identical ordered paths")
    universe_a = metadata_a.get("universe_sha256")
    universe_b = metadata_b.get("universe_sha256")
    if not universe_a or universe_a != universe_b:
        raise ValueError("model score artifacts must identify the same embedding universe")
    threshold_a = thresholds[names[0]]
    threshold_b = thresholds[names[1]]
    pred_a = probs_a >= threshold_a
    pred_b = probs_b >= threshold_b
    disagreements = np.where(pred_a != pred_b)[0]
    all_ranked = sorted(disagreements, key=lambda index: abs(probs_a[index] - probs_b[index]), reverse=True)
    cohort_payload = [
        {
            "image": paths_a[index],
            "models": {
                names[0]: {"probability": float(probs_a[index]), "prediction": "yes" if pred_a[index] else "no", "threshold": threshold_a},
                names[1]: {"probability": float(probs_b[index]), "prediction": "yes" if pred_b[index] else "no", "threshold": threshold_b},
            },
        }
        for index in all_ranked
    ]
    cohort_sha256 = hashlib.sha256(
        json.dumps(cohort_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    comparison_payload = {
        "models": names,
        "score_sha256": {name: _file_sha256(models[name]) for name in names},
        "thresholds": thresholds,
        "shared_images": len(paths_a),
        "total_disagreements": len(disagreements),
        "cohort_sha256": cohort_sha256,
    }
    comparison_id = hashlib.sha256(
        json.dumps(comparison_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    score_metadata = {names[0]: metadata_a, names[1]: metadata_b}
    ranked = all_ranked
    if count > 0:
        ranked = ranked[:count]
    label_maps = {name: {record["image"]: record.get("label", "unknown") for record in _load_jsonl(path)} for name, path in labels.items()}
    audit_map = _audit_by_image(audit_paths)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    wins_a = wins_b = audited = 0
    case_records = []

    for rank, index in enumerate(ranked, 1):
        image_path = paths_a[index]
        probability_a = float(probs_a[index])
        probability_b = float(probs_b[index])
        prediction_a = "yes" if pred_a[index] else "no"
        prediction_b = "yes" if pred_b[index] else "no"
        audit = audit_map.get(image_path, {})
        vision = audit.get("vision_label", audit.get("label"))
        outcome = "unaudited"
        if vision in {"yes", "no"}:
            audited += 1
            correct_a = prediction_a == vision
            correct_b = prediction_b == vision
            if correct_a and not correct_b:
                outcome = "win-a"
                wins_a += 1
            elif correct_b and not correct_a:
                outcome = "win-b"
                wins_b += 1
        label_text = " / ".join(f"{name}: {values.get(image_path,'-')}" for name, values in label_maps.items()) or "No dataset label"
        asset = _asset_for(image_path, output_dir)
        case_records.append({
            "image": image_path,
            "comparison_id": comparison_id,
            "comparison_complete": count == 0,
            "total_disagreements": len(disagreements),
            "cohort_sha256": cohort_sha256,
            "classifier_sha256": {
                name: score_metadata[name].get("classifier_sha256") for name in names
            },
            "universe_sha256": {
                name: score_metadata[name].get("universe_sha256") for name in names
            },
            "divergence": abs(probability_a - probability_b),
            "models": {
                names[0]: {"probability": probability_a, "prediction": prediction_a, "threshold": threshold_a},
                names[1]: {"probability": probability_b, "prediction": prediction_b, "threshold": threshold_b},
            },
            "dataset_labels": {name: values.get(image_path) for name, values in label_maps.items()},
            "vision_label": vision,
            "outcome": outcome,
            "reason": audit.get("reason"),
        })
        cards.append(f"""<article class="case {outcome}" data-tags="{outcome} {_e(prediction_a)}-{_e(prediction_b)}">
<a href="{_e(asset)}" target="_blank"><img loading="lazy" src="{_e(asset)}" alt="disagreement {rank}"></a><div class="body">
<div class="row"><span class="mono">#{rank:02d} / gap {abs(probability_a-probability_b):.4f}</span><span class="badge {_e(vision or 'unknown')}">audit {_e(vision or 'pending')}</span></div>
<div class="row"><span>{_e(names[0])} / {_e(prediction_a)}</span><strong>{probability_a:.4f}</strong></div><div class="prob"><i style="width:{probability_a*100:.2f}%"></i></div>
<div class="row"><span>{_e(names[1])} / {_e(prediction_b)}</span><strong>{probability_b:.4f}</strong></div><div class="prob"><i style="width:{probability_b*100:.2f}%"></i></div>
<p class="reason">{_e(audit.get('reason','Independent visual verdict pending.'))}</p><div class="mono">{_e(label_text)}</div>
<div class="path mono">{_e(_display_path(image_path))}</div></div></article>""")

    same = len(paths_a) - len(disagreements)
    content = f"""<div class="metrics"><div class="metric"><strong>{len(paths_a):,}</strong><span>shared scored images</span></div>
<div class="metric"><strong>{len(disagreements)}</strong><span>prediction disagreements</span></div><div class="metric"><strong>{same:,}</strong><span>same predicted label</span></div>
<div class="metric"><strong>{wins_a}</strong><span>{_e(names[0])} audited wins</span></div><div class="metric"><strong>{wins_b}</strong><span>{_e(names[1])} audited wins</span></div></div>
<section data-filter-root><div class="section-head"><div><div class="eyebrow">full-universe comparison</div><h2>{len(ranked)} disagreements shown</h2></div>
<p>Only different predicted labels are shown, ranked by absolute probability gap. {audited} displayed cases have an independent visual verdict.</p></div>
<div class="filters"><button class="filter active" data-filter="all">All</button><button class="filter" data-filter="win-a">{_e(names[0])} wins</button>
<button class="filter" data-filter="win-b">{_e(names[1])} wins</button><button class="filter" data-filter="unaudited">Audit pending</button></div>
<div class="empty hidden">No cases match this filter.</div><div class="grid">{''.join(cards)}</div></section>"""
    target = output_dir / "models.html"
    target.write_text(_page(title, "Only prediction-label disagreements are shown; probability gaps reveal incompatible decision boundaries.", content), encoding="utf-8")
    stale_queue = output_dir / "model_cases.jsonl"
    stale_queue.unlink(missing_ok=True)
    with open(_private_queue_dir(output_dir) / "model_cases.jsonl", "w", encoding="utf-8") as f:
        for record in case_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _write_index(output_dir)
    return target


def create_static_server(directory: str | Path, host: str, port: int) -> ThreadingHTTPServer:
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError(f"workbench directory does not exist: {directory}")

    class WorkbenchHandler(SimpleHTTPRequestHandler):
        def _allowed(self) -> bool:
            path = unquote(urlparse(self.path).path)
            if path in {"/", "/index.html", "/dataset.html", "/models.html"}:
                relative = "index.html" if path == "/" else path.lstrip("/")
                asset_request = False
            elif path.startswith("/assets/") and path.count("/") == 2 and path.endswith(".jpg"):
                relative = path.lstrip("/")
                asset_request = True
            else:
                return False
            candidate = directory / relative
            target = candidate.resolve()
            try:
                target.relative_to(directory)
                if asset_request:
                    target.relative_to((directory / "assets").resolve())
            except ValueError:
                return False
            return target.is_file() and not candidate.is_symlink()

        def do_GET(self):
            if not self._allowed():
                self.send_error(404)
                return
            super().do_GET()

        def do_HEAD(self):
            if not self._allowed():
                self.send_error(404)
                return
            super().do_HEAD()

    handler = partial(WorkbenchHandler, directory=str(directory))
    return ThreadingHTTPServer((host, port), handler)


def serve_workbench(directory: str | Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_static_server(directory, host, port)
    print(f"Serving {Path(directory).resolve()} at http://{host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
