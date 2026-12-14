"""Create portfolio assets from the three measured result figures."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "Projects"
ASSETS = ROOT / "assets"
FONT = Path("/usr/share/fonts/opentype/inter")
BG, PANEL, COLOR, MUTED = "#081321", "#112236", "#f0f6ff", "#aebfd2"


def font(size, weight="Regular"):
    path = FONT / f"Inter-{weight}.otf"
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)


def read(project):
    return json.loads((DIR / project / "report.json").read_text())


def generate():
    ASSETS.mkdir(exist_ok=True)
    urban = "01-urban-growth-intelligence"
    radar = "02-sentinel1-deformation"
    climate = "03-climate-heat-exposure"
    u, r, c = (read(p) for p in (urban, radar, climate))
    records = [
        ("Urban growth", "Bengaluru region", f"{u['cells_test']:,}", "held-out raster cells",
         DIR / urban / "urban-results.png", "#61e5c6"),
        ("Ground motion", "Campi Flegrei", f"{r['heldout_edge_errors']['weighted_epoch_inversion']['mae_mm']:.2f} mm",
         "held-out LOS MAE", DIR / radar / "deformation.png", "#a9bbff"),
        ("Heat exposure", "Bengaluru region", f"{c['n_days']:,}", "warm-season days",
         DIR / climate / "heat-exposure.png", "#ffc88f"),
    ]
    cover = Image.new("RGB", (1200, 575), BG)
    draw = ImageDraw.Draw(cover)
    draw.text((58, 45), "Geospatial Intelligence Workbench", font=font(47, "Bold"), fill=COLOR)
    draw.text((61, 111), "Public satellite and climate data · regional benchmarks", font=font(23), fill=MUTED)
    for index, (title, region, metric, label, source, tone) in enumerate(records):
        x = 56 + index * 371
        draw.rounded_rectangle((x, 180, x + 347, 510), radius=15, fill=PANEL, outline="#293c55", width=2)
        draw.text((x + 22, 203), title, font=font(24, "Bold"), fill=COLOR)
        draw.text((x + 22, 237), region, font=font(17), fill=MUTED)
        with Image.open(source) as figure:
            thumb = ImageOps.contain(figure.convert("RGB"), (301, 124), method=Image.Resampling.LANCZOS)
        cover.paste(thumb, (x + 23, 277))
        draw.text((x + 22, 413), metric, font=font(37, "Bold"), fill=tone)
        draw.text((x + 22, 463), label, font=font(16), fill=MUTED)
    cover.save(ASSETS / "cover.webp", quality=93)
    frames = []
    for title, region, _, _, source, tone in records:
        card = Image.new("RGB", (1120, 620), BG)
        draw = ImageDraw.Draw(card)
        draw.text((36, 27), title, font=font(40, "Bold"), fill=tone)
        draw.text((38, 78), region, font=font(20), fill=MUTED)
        with Image.open(source) as figure:
            panel = ImageOps.contain(figure.convert("RGB"), (1048, 462), method=Image.Resampling.LANCZOS)
        card.paste(panel, ((1120 - panel.width) // 2,(470 - panel.height) // 2 + 114))
        frames.append(card)
    frames[0].save(ASSETS / "benchmark-gallery.gif", save_all=True, append_images=frames[1:],
                   loop=0, duration=[3500,3500,3500], optimize=True)


if __name__ == "__main__":
    generate()
