"""Generate a standalone SVG from real formula-learning predictions (stdlib only)."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET


CONCRETE = "https://archive.ics.uci.edu/static/public/165/data.csv"
PRESSURE = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/pressure.csv"
INGREDIENTS = ["Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer",
               "Coarse Aggregate", "Fine Aggregate"]
BLUE, ORANGE, GRAY = "#006c91", "#b7470e", "#475569"


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {key.replace("_", "-"): str(val) for key, val in attrs.items()})


def label(parent, x, y, text, size=13, anchor="start"):
    element(parent, "text", x=x, y=y, font_size=size, text_anchor=anchor).text = text


def panel(svg, x, y, width, title, xlabel, ylabel, series, bounds=None):
    """Draw series of (style, color, [(x, y), ...]); bounds may be shared across panels."""
    g = element(svg, "g", transform=f"translate({x} {y})")
    label(g, 0, 0, title, 16)
    label(g, 0, 23, ylabel)
    points = [p for _, _, values in series for p in values]
    limits = bounds or [(min(axis), max(axis)) for axis in zip(*points)]
    (xmin, xmax), (ymin, ymax) = limits
    ymin, ymax = ymin - (ymax-ymin)*0.04, ymax + (ymax-ymin)*0.04
    left, right, top, bottom = 53, width-14, 33, 207

    def pos(a, b):
        return (left + (a-xmin)/(xmax-xmin or 1)*(right-left),
                bottom - (b-ymin)/(ymax-ymin or 1)*(bottom-top))

    for i in range(5):
        t = i / 4
        a, b = xmin+t*(xmax-xmin), ymin+t*(ymax-ymin)
        px, py = pos(a, b)
        element(g, "line", x1=left, y1=py, x2=right, y2=py, stroke="#d7dee4")
        label(g, left-6, py+4, f"{b:.3g}", 11, "end")
        label(g, px, bottom+16, f"{a:.3g}", 11, "middle")
    label(g, (left+right)/2, bottom+38, xlabel, anchor="middle")
    for style, color, values in series:
        coords = [pos(a, b) for a, b in values]
        if style in ("dots", "rings"):
            for px, py in coords:
                element(g, "circle", cx=px, cy=py, r=3, stroke=color,
                        fill=color if style == "dots" else "white", opacity=0.8)
        else:
            element(g, "polyline", points=" ".join(f"{a:.2f},{b:.2f}" for a,b in coords),
                    fill="none", stroke=color, stroke_width=2,
                    stroke_dasharray="6 4" if style == "dashed" else "none")


def recipe(row):
    return tuple(row[k] for k in INGREDIENTS)


def split(rows, concrete):
    if concrete:
        # Stable across platforms, independent of source row order and targets.
        keys = sorted({recipe(r) for r in rows},
                      key=lambda key: hashlib.sha256(repr(key).encode()).digest())
        buckets = {key: i % 10 for i, key in enumerate(keys)}
        ids = [buckets[recipe(r)] for r in rows]
        return [[r for r, k in zip(rows, ids) if k in slots]
                for slots in [range(6), [6], [7], [8, 9]]]
    # Interleave temperatures so this tiny tutorial tests interpolation.
    ordered = sorted(rows, key=lambda r: r["temperature"])
    return [[r for i, r in enumerate(ordered) if i % 5 in slots]
            for slots in [[0, 3], [1], [2], [4]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=["concrete", "pressure"])
    parser.add_argument("--out", type=Path, required=True, help="new directory for this run")
    parser.add_argument("--cli", default="formula-learning", help="installed CLI or executable path")
    args = parser.parse_args()
    concrete = args.demo == "concrete"
    x = "Age" if concrete else "temperature"
    target = "Concrete compressive strength" if concrete else "pressure"
    inputs = INGREDIENTS+[x] if concrete else [x]
    url = CONCRETE if concrete else PRESSURE
    with urlopen(url, timeout=30) as response:
        raw = response.read()
    rows = [{k: float(r[k]) for k in [*inputs, target]}
            for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))]
    train, va, vb, test = split(rows, concrete)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    exe = str(Path(args.cli).resolve()) if Path(args.cli).is_file() else args.cli

    def cli(*arguments):
        return subprocess.run([exe, *arguments], cwd=out, check=True, text=True,
                              stdout=subprocess.PIPE, encoding="utf-8").stdout

    for name, part in zip(["train", "a", "b", "test"], [train, va, vb, test]):
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[*inputs, target])
            writer.writeheader()
            writer.writerows(part)
    fit_args = ["--train", "train.csv", "--inputs", ",".join(inputs), "--outputs", target]
    cli("fit", *fit_args, "--out", "linear.json")
    discovery = json.loads(cli("discover", *fit_args, "--validation", "a.csv",
                               "--validation", "b.csv", "--out", "discovered.json"))
    models = ["linear", "discovered"]

    def predict(model, data):
        result = json.loads(cli("evaluate", "--model", model+".json", "--data", data,
                                "--output-format", "json"))
        return [r[target] for r in result]

    scores = {m: json.loads(cli("score", "--model", m+".json", "--data", "test.csv")) for m in models}
    pred = {m: predict(m, "test.csv") for m in models}
    report = dict(source=url, sha256=hashlib.sha256(raw).hexdigest(),
                  split_rows=list(map(len, [train, va, vb, test])), discovery=discovery, test_scores=scores)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1100 680",
                     attrib={"font-family": "system-ui, sans-serif", "fill": "#172b40"})
    title = "Concrete strength on unseen recipes" if concrete else "Mercury vapor pressure: testing the limits of a quadratic"
    element(svg, "title").text = title
    element(svg, "rect", width=1100, height=680, fill="white")
    label(svg, 30, 36, title, 25)
    label(svg, 30, 61, "Dashed blue: linear fit     Solid orange: discovered formula     Dots: measurements")
    if concrete:
        groups = {}
        for r in test:
            groups.setdefault(recipe(r), []).append(r)
        keys = sorted(groups, key=lambda key: (-len({r[x] for r in groups[key]}), key))[:3]
        report["illustrated_recipes"] = [dict(zip(INGREDIENTS, key)) for key in keys]
        curves = [groups[key] for key in keys]
    else:
        curves = [rows]

    for i, observed in enumerate(curves):
        lo, hi = min(r[x] for r in observed), max(r[x] for r in observed)
        grid = [{**{k: observed[0][k] for k in inputs}, x: lo+(hi-lo)*n/80} for n in range(81)]
        gridfile = f"grid-{i+1}.json"
        (out/gridfile).write_text(json.dumps(grid), encoding="utf-8")
        series = [(style, color, list(zip([r[x] for r in grid], predict(m, gridfile))))
                  for m, style, color in zip(models, ["dashed", "solid"], [BLUE, ORANGE])]
        series.append(("dots", GRAY, [(r[x], r[target]) for r in observed if concrete or r not in test]))
        if not concrete:
            series.append(("rings", GRAY, [(r[x], r[target]) for r in test]))
        panel(svg, 30+350*i, 101, 340 if concrete else 1010,
              f"Recipe {i+1} ({len(observed)} measurements)" if concrete else "Pressure curve (open circles: held-out temperatures)",
              "Age (days)" if concrete else "Temperature (°C)", "Strength (MPa)" if concrete else "Pressure (mm Hg)", series)

    actual = [r[target] for r in test]
    values = actual + pred["linear"] + pred["discovered"]
    limits = [(min(values), max(values))]*2
    if not concrete:
        errors = [0.0] + [a-p for m in models for a,p in zip(actual,pred[m])]
        limits = [(min(r[x] for r in test), max(r[x] for r in test)), (min(errors), max(errors))]
    for i, (m,color) in enumerate(zip(models, [BLUE, ORANGE])):
        metrics = scores[m]["outputs"][0]
        if concrete:
            series = [("dashed", GRAY, [(v, v) for v in limits[0]]),
                      ("dots", color, list(zip(actual, pred[m])))]
        else:
            series = [("dashed", GRAY, [(min(r[x] for r in test), 0), (max(r[x] for r in test), 0)]),
                      ("rings", color, [(r[x], r[target]-p) for r,p in zip(test,pred[m])])]
        panel(svg, 30+530*i, 395, 510,
              f"{m.capitalize()} | test RMSE {metrics['rmse']:.2f}, MAE {metrics['mae']:.2f}",
              "Actual strength (MPa)" if concrete else "Held-out temperature (°C)",
              "Predicted strength (MPa)" if concrete else "Actual minus predicted (mm Hg)",
              series, limits)
    source = ("I.-C. Yeh, UCI Concrete Compressive Strength (CC BY 4.0), doi:10.24432/C5PK67"
              if concrete else "Source: R datasets::pressure, Weast (1973), via Rdatasets")
    label(svg, 30, 665, f"{source}   |   Test rows: {len(test)}", 12)
    ET.ElementTree(svg).write(out/"demo.svg", encoding="utf-8", xml_declaration=True)
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(out/"demo.svg")


if __name__ == "__main__":
    main()
