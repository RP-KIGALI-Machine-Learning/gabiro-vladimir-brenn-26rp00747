import html
import json
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))

artifact = joblib.load(BASE_DIR / "isoko_model.joblib")
scaler = artifact["scaler"]
kmeans = artifact["kmeans"]
feature_columns = artifact["feature_columns"]
log_columns = artifact["log_columns"]
cluster_means = artifact["cluster_means"]

CLUSTER_INFO = {
    0: {
        "name": "High-value, larger-basket customers",
        "action": "Test premium bundles, spend-threshold rewards, and retention offers.",
    },
    1: {
        "name": "Young, mobile-first starters",
        "action": "Test affordable starter bundles, welcome rewards, and MoMo-linked offers.",
    },
    2: {
        "name": "Loyal, frequent small-basket shoppers",
        "action": "Test visit-based rewards, complementary add-ons, and optional MoMo onboarding.",
    },
}


def md_to_html(text: str) -> str:
    lines = text.splitlines()
    out = []
    in_list = False
    for raw in lines:
        line = raw.strip()
        if not line:
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        escaped = html.escape(line)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
        escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
        if escaped.startswith("### "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{escaped[4:]}</h3>")
        elif escaped.startswith("## "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h2>{escaped[3:]}</h2>")
        elif escaped.startswith("# "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h1>{escaped[2:]}</h1>")
        elif escaped.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{escaped[2:]}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{escaped}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def load_notebook_cells(filename: str):
    nb = json.loads((BASE_DIR / filename).read_text(encoding="utf-8"))
    cells = []
    for cell in nb.get("cells", []):
        ctype = cell.get("cell_type")
        source = "".join(cell.get("source", []))
        if ctype == "markdown":
            cells.append({"type": "markdown", "html": md_to_html(source)})
        elif ctype == "code":
            outputs = []
            for out in cell.get("outputs", []):
                otype = out.get("output_type")
                if otype == "stream":
                    outputs.append({"kind": "text", "content": "".join(out.get("text", []))})
                elif otype in ("execute_result", "display_data"):
                    data = out.get("data", {})
                    if "image/png" in data:
                        img = data["image/png"]
                        if isinstance(img, list):
                            img = "".join(img)
                        outputs.append({"kind": "image", "content": img.strip()})
                    elif "text/html" in data:
                        h = data["text/html"]
                        if isinstance(h, list):
                            h = "".join(h)
                        outputs.append({"kind": "html", "content": h})
                    elif "text/plain" in data:
                        t = data["text/plain"]
                        if isinstance(t, list):
                            t = "".join(t)
                        outputs.append({"kind": "text", "content": t})
            cells.append({
                "type": "code",
                "exec": cell.get("execution_count") or " ",
                "source": source,
                "outputs": outputs,
            })
    return cells


@app.route("/")
@app.route("/q1")
def q1():
    cells = load_notebook_cells("Q1_Isoko_Customer_Segmentation.ipynb")
    return render_template("notebook.html", active="q1", title="Question 1 - Isoko Customer Segmentation", cells=cells)


@app.route("/q2")
def q2():
    cells = load_notebook_cells("Q2_Rwanda_Energy_Segmentation.ipynb")
    return render_template("notebook.html", active="q2", title="Question 2 - Rwanda Energy Segmentation", cells=cells)


@app.route("/predict", methods=["GET"])
def predict_page():
    return render_template("predict.html", active="predict")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    row = pd.DataFrame([{col: float(data[col]) for col in feature_columns}])[feature_columns]

    transformed = row.copy()
    for col in log_columns:
        transformed[col] = np.log1p(transformed[col])

    X_scaled = scaler.transform(transformed)
    pred = int(kmeans.predict(X_scaled)[0])
    distances = [round(float(d), 3) for d in kmeans.transform(X_scaled)[0]]

    return jsonify({
        "cluster": pred,
        "name": CLUSTER_INFO[pred]["name"],
        "action": CLUSTER_INFO[pred]["action"],
        "distances": distances,
        "means": cluster_means[pred],
    })


@app.route("/figures/<path:filename>")
def figures(filename):
    return send_from_directory(BASE_DIR / "figures", filename)


@app.route("/screenshots/<path:filename>")
def screenshots(filename):
    return send_from_directory(BASE_DIR / "screenshots", filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
