"""Gradio web page for the lead scorer.

Fill in a customer, press the button, and see the score from Triton plus the
LLM's two-sentence note. The page only talks to the FastAPI gateway (/health and
/explain); it never calls Triton or the LLM directly.

    python ui/app.py                    # from the repo root, opens on :7860
    GRADIO_SHARE=1 python ui/app.py     # also prints a public *.gradio.live link (Colab)

Settings: GATEWAY_URL (default http://localhost:8080), GRADIO_SHARE, GRADIO_PORT.
"""
import json
import os
from pathlib import Path

import gradio as gr
import httpx

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8080").rstrip("/")
SHARE = os.getenv("GRADIO_SHARE", "0") == "1"
PORT = int(os.getenv("GRADIO_PORT", "7860"))

# Read the allowed category values from the same file the gateway uses.
META = json.loads((Path(__file__).resolve().parent.parent / "model_repository" / "metadata.json").read_text())
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
CHOICES = {f: sorted(n[len(f) + 1:] for n in META["feature_names"] if n.startswith(f + "_")) for f in CATEGORICAL}
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
CHOICES["month"] = [m for m in MONTHS if m in CHOICES["month"]]

FIELDS = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
          "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]
NUMERIC = {"age", "balance", "day", "campaign", "pdays", "previous"}

# Two example customers: one the model likes, one it does not.
EXAMPLES = [
    [35, "student", "single", "tertiary", "no", 3200, "no", "no", "cellular", 12, "oct", 1, 95, 2, "success"],
    [41, "management", "married", "tertiary", "no", 1500, "no", "no", "cellular", 15, "mar", 1, -1, 0, "unknown"],
    [48, "blue-collar", "married", "primary", "no", 120, "yes", "yes", "unknown", 20, "may", 6, -1, 0, "unknown"],
]


def check_services() -> str:
    try:
        r = httpx.get(f"{GATEWAY_URL}/health", timeout=5)
    except httpx.HTTPError:
        return f"Gateway: not reachable at {GATEWAY_URL}. Start it first (see README)."
    body = r.json()
    body = body.get("detail", body) if r.status_code != 200 else body
    triton = "ready" if body.get("triton_ready") else "NOT ready"
    llm = body.get("llm", "unknown")
    return f"Gateway: up | Triton ({body.get('model')}): {triton} | LLM explainer: {llm}"


def score(*values):
    customer = {}
    for name, value in zip(FIELDS, values):
        customer[name] = int(value) if name in NUMERIC else value
    try:
        r = httpx.post(f"{GATEWAY_URL}/explain", json=customer, timeout=120)
    except httpx.HTTPError as exc:
        return "### Gateway not reachable", "", f"Could not reach {GATEWAY_URL}: {exc!r}", {}
    if r.status_code != 200:
        return f"### Error {r.status_code}", "", r.text[:500], {}

    res = r.json()
    p = res["probability"]
    if res["decision"] == "call":
        headline = f"## {p:.1%} chance of saying yes: **CALL** this customer"
    else:
        headline = f"## {p:.1%} chance of saying yes: **SKIP** for now"
    rule = (f"The call cutoff is {res['threshold']:.1%} (tuned for F1). "
            f"About 12% of all customers say yes, so {p:.1%} is "
            f"{p / 0.117:.1f}x the average.")
    if res.get("explanation"):
        note = res["explanation"]
    else:
        note = ("(No LLM note this time. The score above still came from Triton.)\n"
                f"Reason: {res.get('llm_error') or 'unknown'}")
    timings = {
        "triton_ms": res.get("triton_ms"),
        "llm_ms": res.get("llm_ms"),
        "llm_error": res.get("llm_error"),
        "raw_response": res,
    }
    return headline, rule, note, timings


with gr.Blocks(title="Term-Deposit Lead Scorer") as demo:
    gr.Markdown(
        "# Term-Deposit Lead Scorer\n"
        "Scores a bank customer with a GradientBoosting model served on **NVIDIA Triton** "
        "(ONNX, dynamic batching), then asks a small open LLM on **vLLM** (or the CPU fallback) "
        "for a two-sentence note. The note describes the profile; it does not know the "
        "model's real reasons."
    )
    status = gr.Markdown(check_services())
    refresh = gr.Button("Check services", size="sm")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Customer")
            age = gr.Slider(18, 95, value=41, step=1, label="age")
            job = gr.Dropdown(CHOICES["job"], value="management", label="job")
            marital = gr.Dropdown(CHOICES["marital"], value="married", label="marital")
            education = gr.Dropdown(CHOICES["education"], value="tertiary", label="education")
            default = gr.Dropdown(CHOICES["default"], value="no", label="has credit in default?")
            balance = gr.Number(value=1500, precision=0, label="balance (EUR, yearly average)")
            housing = gr.Dropdown(CHOICES["housing"], value="no", label="housing loan?")
            loan = gr.Dropdown(CHOICES["loan"], value="no", label="personal loan?")
        with gr.Column():
            gr.Markdown("### Campaign")
            contact = gr.Dropdown(CHOICES["contact"], value="cellular", label="contact type")
            day = gr.Slider(1, 31, value=15, step=1, label="day of month of last contact")
            month = gr.Dropdown(CHOICES["month"], value="mar", label="month of last contact")
            campaign = gr.Number(value=1, precision=0, minimum=1, label="calls in this campaign")
            pdays = gr.Number(value=-1, precision=0, label="days since last campaign (-1 = never)")
            previous = gr.Number(value=0, precision=0, minimum=0, label="calls in earlier campaigns")
            poutcome = gr.Dropdown(CHOICES["poutcome"], value="unknown", label="earlier campaign outcome")

    inputs = [age, job, marital, education, default, balance, housing, loan,
              contact, day, month, campaign, pdays, previous, poutcome]
    gr.Examples(EXAMPLES, inputs=inputs, label="Example customers (click one, then Score)")
    go = gr.Button("Score and explain", variant="primary")

    headline = gr.Markdown()
    rule = gr.Markdown()
    note = gr.Textbox(label="LLM note for the sales team", lines=3)
    details = gr.JSON(label="Timings and raw response")

    go.click(score, inputs=inputs, outputs=[headline, rule, note, details])
    refresh.click(check_services, outputs=status)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=PORT, share=SHARE)
