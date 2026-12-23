"""Create the sample knowledge base under data/samples.

    python scripts/generate_sample_data.py

Everything describes a fictional product (the "Sprig-4" greenhouse robot), so a
correct answer can only come from retrieval, not from the model's training data.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"

BLUE, RED, YELLOW, GREEN = "#1a73e8", "#d93025", "#f9ab00", "#188038"
INK, GREY = "#202124", "#dadce0"

OPERATIONS_TXT = """Sprig-4 Greenhouse Robot: Operations Guide

Battery and charging
The Sprig-4 runs for 6.5 hours on a full battery under normal load. A full charge takes 90 minutes on the standard dock. When the battery drops below 15 percent the robot returns to its dock on its own.

Payload and movement
The maximum payload is 4 kilograms. The robot moves at up to 0.8 metres per second in open aisles and slows to 0.3 metres per second when it detects a person within two metres.

Environment
The robot is rated for air temperatures between 5 and 42 degrees Celsius. It must not be used while overhead misting is running.

Error codes
E-04 means a wheel motor has stalled. Check the wheels for tangled vines.
E-17 means the irrigation nozzle is blocked. Flush the nozzle with clean water and restart the watering cycle.
E-31 means the camera lens is fogged. Wait two minutes for the lens heater to clear it.

Maintenance
Clean the camera lens every week. Replace the air filter every three months. Lubricate the arm joints after 500 hours of use.
"""

HANDBOOK_SECTIONS = [
    (
        "Release process",
        "Software releases for the Sprig-4 fleet are deployed on Tuesdays only. Each release "
        "goes first to the two robots in Greenhouse A, which act as canaries for 48 hours. "
        "If no error rate increase is observed, the release is rolled out to all greenhouses.",
    ),
    (
        "Rollback",
        "Any engineer on call may roll back a release without approval. The rollback command "
        "restores the previous firmware image and takes about six minutes per robot.",
    ),
    (
        "On-call rotation",
        "The on-call rotation lasts one week and changes every Monday at 09:00. The secondary "
        "engineer is paged if the primary does not acknowledge within 15 minutes.",
    ),
]

REPORT_PAGES = [
    (
        "1. Overview",
        "The Sprig-4 is an autonomous greenhouse robot developed by the fictional company "
        "Verdant Robotics. It patrols crop rows, photographs leaves, detects early signs of "
        "disease and waters individual plants. The pilot deployment covers three greenhouses "
        "growing tomatoes and peppers.",
    ),
    (
        "2. Perception model",
        "Leaf disease detection uses LeafNet, a convolutional neural network trained on 12,000 "
        "labelled leaf photographs. It distinguishes four classes: healthy, powdery mildew, "
        "early blight and nutrient deficiency. On the held-out test set LeafNet reaches 92.4 "
        "percent accuracy. The weakest class is nutrient deficiency, which is often confused "
        "with early blight. Inference runs on the robot in 45 milliseconds per image.",
    ),
    (
        "3. Safety and data",
        "An emergency stop button is mounted on both sides of the chassis. Leaf photographs are "
        "kept for 30 days and then deleted unless they were flagged for model retraining. No "
        "images of people are stored: a filter on the robot discards any frame containing a "
        "person before it is uploaded.",
    ),
]

CONTEXT_ENTRIES = [
    {
        "title": "Pilot budget note",
        "text": "The approved budget for the Sprig-4 pilot in 2026 is 180,000 euros. About 40 "
        "percent is reserved for hardware. The pilot review meeting is scheduled for the second "
        "week of March.",
    }
]


def font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, size: int,
             fill: str = INK) -> None:
    draw.multiline_text(xy, text, font=font(size), fill=fill, anchor="mm", align="center")


def flow_diagram(path: Path, title: str, subtitle: str, blocks: list[tuple[str, str]]) -> None:
    """Boxes joined by arrows, left to right."""
    box_w, box_h, gap, margin = 150, 130, 46, 40
    width = margin * 2 + len(blocks) * box_w + (len(blocks) - 1) * gap
    image = Image.new("RGB", (width, 380), "white")
    draw = ImageDraw.Draw(image)
    centered(draw, (width / 2, 48), title, 30)
    top, mid = 130, 130 + box_h / 2
    for index, (label, colour) in enumerate(blocks):
        left = margin + index * (box_w + gap)
        draw.rounded_rectangle((left, top, left + box_w, top + box_h), 14,
                               outline=colour, width=5)
        centered(draw, (left + box_w / 2, mid), label, 20)
        if index < len(blocks) - 1:
            start, end = left + box_w + 6, left + box_w + gap - 6
            draw.line((start, mid, end, mid), fill=INK, width=4)
            draw.polygon([(end, mid), (end - 12, mid - 8), (end - 12, mid + 8)], fill=INK)
    centered(draw, (width / 2, 320), subtitle, 20, "#5f6368")
    image.save(path)


def bar_chart(path: Path) -> None:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    values = [120, 150, 210, 260, 340, 390]
    image = Image.new("RGB", (900, 520), "white")
    draw = ImageDraw.Draw(image)
    centered(draw, (450, 40), "Tomato harvest per month, Greenhouse A (kg)", 28)
    base, top = 450, 100
    draw.line((80, base, 860, base), fill=INK, width=3)
    for index, (month, value) in enumerate(zip(months, values)):
        left = 110 + index * 125
        height = (base - top) * value / 400
        draw.rectangle((left, base - height, left + 80, base), fill=GREEN)
        centered(draw, (left + 40, base - height - 18), str(value), 22)
        centered(draw, (left + 40, base + 26), month, 22)
    image.save(path)


def report_pdf(path: Path) -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_creation_date(datetime(2026, 1, 1, tzinfo=timezone.utc))  # reproducible file
    for heading, body in REPORT_PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "Sprig-4 Technical Report", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 10, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 12)
        pdf.multi_cell(0, 7, body)
    pdf.output(str(path))


def handbook_docx(path: Path) -> None:
    import docx

    document = docx.Document()
    document.add_heading("Sprig-4 Team Handbook", level=1)
    for heading, body in HANDBOOK_SECTIONS:
        document.add_heading(heading, level=2)
        document.add_paragraph(body)
    document.save(str(path))


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    (SAMPLES / "sprig4_operations.txt").write_text(OPERATIONS_TXT, encoding="utf-8")
    handbook_docx(SAMPLES / "sprig4_team_handbook.docx")
    report_pdf(SAMPLES / "sprig4_technical_report.pdf")
    (SAMPLES / "context_entries.json").write_text(
        json.dumps(CONTEXT_ENTRIES, indent=2), encoding="utf-8"
    )
    flow_diagram(
        SAMPLES / "leafnet_architecture.png",
        "LeafNet: convolutional neural network architecture",
        "Leaf photograph in, disease class probabilities out",
        [
            ("Input\n224x224x3", BLUE),
            ("Conv 3x3\n32 filters", RED),
            ("Max pool\n2x2", YELLOW),
            ("Conv 3x3\n64 filters", RED),
            ("Max pool\n2x2", YELLOW),
            ("Dense\n128 units", GREEN),
            ("Softmax\n4 classes", BLUE),
        ],
    )
    flow_diagram(
        SAMPLES / "telemetry_pipeline.png",
        "Sensor telemetry data pipeline",
        "Readings are buffered on the gateway when the network is down",
        [
            ("Robot\nsensors", BLUE),
            ("Edge\ngateway", RED),
            ("MQTT\nbroker", YELLOW),
            ("Time-series\ndatabase", GREEN),
            ("Grower\ndashboard", BLUE),
        ],
    )
    bar_chart(SAMPLES / "harvest_chart.png")
    print(f"Sample data written to {SAMPLES}")


if __name__ == "__main__":
    main()
