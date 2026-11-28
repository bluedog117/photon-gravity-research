"""Render the editable manuscript and its interval figure with ReportLab."""
import argparse
from html import escape
from pathlib import Path

from reportlab.graphics import renderSVG
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
INK = colors.HexColor('#18334b')


def figure():
    drawing = Drawing(455, 126)
    x = lambda value: 150 + (value - 40) * 4.7
    for y, label, lo, hi in [
        (101, 'Plus dominant band', 47.05, 47.15),
        (79, 'Cross allowed state', 49.39587, 49.39590),
        (57, 'Cross nonzero line', 62.35326, 63.32578),
        (35, 'Cross dominant band', 97.5, 99.5),
    ]:
        drawing.add(String(0, y-3, label, fontName='Body', fontSize=10))
        drawing.add(Line(x(lo), y, x(hi), y, strokeColor=INK, strokeWidth=5))
        for endpoint in (lo, hi):
            drawing.add(Line(x(endpoint), y-4, x(endpoint), y+4, strokeColor=INK))
    drawing.add(Line(x(40), 21, x(104), 21, strokeColor=colors.grey))
    for tick in range(40, 101, 10):
        drawing.add(String(x(tick), 7, str(tick), textAnchor='middle', fontSize=9))
    return drawing


def render(font):
    pdfmetrics.registerFont(TTFont('Body', str(font)))
    styles = {
        'title': ParagraphStyle('title', fontName='Body', fontSize=23, leading=27, textColor=INK, spaceAfter=14),
        'head': ParagraphStyle('head', fontName='Body', fontSize=16, leading=20, textColor=INK, spaceBefore=14, spaceAfter=6, keepWithNext=True),
        'body': ParagraphStyle('body', fontName='Body', fontSize=11, leading=15, spaceAfter=8),
        'cell': ParagraphStyle('cell', fontName='Body', fontSize=9, leading=12),
    }
    story = []
    source = (ROOT/'manuscript.md').read_text()
    # Use the equivalent angle-bracket glyphs available in the PDF font.
    lines = source.translate(str.maketrans('⟨⟩', '〈〉')).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line:
            continue
        if line.startswith('|'):
            rows = [line, lines[i+1]]
            i += 2
            while i < len(lines) and lines[i].startswith('|'):
                rows.append(lines[i])
                i += 1
            cells = [[Paragraph(escape(s.strip()), styles['cell']) for s in row.strip('|').split('|')] for row in rows]
            widths = [190, 120, 145] if len(cells[0]) == 3 else [125, 65, 133, 132]
            table = Table(cells, colWidths=widths, repeatRows=1)
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7eef5')),
                                       ('LINEBELOW',(0,0),(-1,0),0.5,INK), ('VALIGN',(0,0),(-1,-1),'TOP')]))
            story.extend([table, Spacer(1, 10)])
        elif line.startswith('![Certified frequency intervals]'):
            drawing = figure()
            story.append(drawing)
            svg = renderSVG.drawToString(drawing).replace('font-family: Body', 'font-family: sans-serif')
            (ROOT/'frequency-intervals.svg').write_text(svg)
        else:
            style = 'head' if line.startswith('## ') else 'title' if line.startswith('# ') else 'body'
            story.append(Paragraph(escape(line.lstrip('# ') if style != 'body' else line), styles[style]))
    def footer(canvas, doc):
        canvas.setFillColor(INK)
        canvas.setFont('Helvetica', 9)
        canvas.drawString(70, 35, 'Gu–Wen N-type lattice model')
        canvas.drawRightString(542, 35, str(doc.page))
    SimpleDocTemplate(str(ROOT/'manuscript.pdf'), pagesize=(612,792), leftMargin=72, rightMargin=72,
                      topMargin=57, bottomMargin=55, title=lines[0][2:], author=lines[2].split(' · ', 1)[0]).build(
                          story, onFirstPage=footer, onLaterPages=footer)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--font', type=Path, default=Path('/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
    render(parser.parse_args().font)
