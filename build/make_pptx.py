"""Writes presentation/hybrid_recommender.pptx  (run from the project root).

Numbers in charts and tables are read from report/tables/*.tex, results/network_analysis.json
and the dataset, so the slides follow the notebook.
"""
import os, sys, re, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
sys.path.insert(0, "src")
import numpy as np
from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.oxml import parse_xml
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_THEME_COLOR as TC
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR, PP_PLACEHOLDER
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_MARKER_STYLE
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
import hybrid_rec as H

N = json.load(open("results/network_analysis.json"))


def tex(name):
    """Rows of a LaTeX table: list of lists of plain strings (header first)."""
    s = open(f"report/tables/{name}.tex", encoding="utf-8").read()
    s = s[s.index("\\toprule"):s.index("\\bottomrule")]
    rows = []
    for line in s.split("\\\\"):
        line = re.sub(r"\\(toprule|midrule|addlinespace)", "", line).strip()
        if line:
            rows.append([c.replace("\\%", "%").replace("\\_", "_").strip() for c in re.split(r"(?<!\\)&", line)])
    return rows


def num(s):
    return float(re.match(r"\s*([+-]?[\d.]+)", s).group(1))


def by_name(name):
    return {r[0]: r[1:] for r in tex(name)[1:]}


# ---------------------------------------------------------------- theme and layouts
INK, WHITE, NIGHT, MIST = TC.TEXT_1, TC.BACKGROUND_1, TC.TEXT_2, TC.BACKGROUND_2
TEAL, GOLD, CORAL, GREY, PLUM, GREEN = (TC.ACCENT_1, TC.ACCENT_2, TC.ACCENT_3, TC.ACCENT_4, TC.ACCENT_5, TC.ACCENT_6)
THEME = dict(dk1="1D1B2A", lt1="FFFFFF", dk2="221C3B", lt2="F2F1F6", accent1="0F7C8C", accent2="C98A12",
             accent3="C9453B", accent4="6B6880", accent5="6A4C93", accent6="3D8B57", hlink="0F7C8C", folHlink="6A4C93")

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
master = prs.slide_master
tp = master.part.part_related_by(RT.THEME)
root = etree.fromstring(tp.blob)
scheme = root.find(".//" + qn("a:clrScheme"))
for tag, hexv in THEME.items():
    el = scheme.find(qn("a:" + tag))
    for ch in list(el):
        el.remove(ch)
    etree.SubElement(el, qn("a:srgbClr")).set("val", hexv)
for tag, face in (("majorFont", "Cambria"), ("minorFont", "Calibri")):
    root.find(".//" + qn("a:" + tag)).find(qn("a:latin")).set("typeface", face)
tp._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def place(ph, x, y, w, h):
    ph.left, ph.top, ph.width, ph.height = Inches(x), Inches(y), Inches(w), Inches(h)


def style(ph, size, color, bold=False, align="l", anchor="ctr"):
    tx = ph._element.find(qn("p:txBody"))
    bp = tx.find(qn("a:bodyPr"))
    bp.set("anchor", anchor)
    lst = tx.find(qn("a:lstStyle"))
    for ch in list(lst):
        lst.remove(ch)
    p = etree.SubElement(lst, qn("a:lvl1pPr"))
    p.set("algn", align)
    p.set("marL", "0"); p.set("indent", "0")
    etree.SubElement(p, qn("a:buNone"))
    r = etree.SubElement(p, qn("a:defRPr"))
    r.set("sz", str(size * 100)); r.set("b", "1" if bold else "0")
    f = etree.SubElement(etree.SubElement(r, qn("a:solidFill")), qn("a:schemeClr"))
    f.set("val", color)


for ph in master.placeholders:
    t = ph.placeholder_format.type
    if t == PP_PLACEHOLDER.TITLE:
        place(ph, .6, .35, 12.1, .85)
    elif t == PP_PLACEHOLDER.BODY:
        place(ph, .6, 1.5, 12.1, 5.2)
    else:
        place(ph, {PP_PLACEHOLDER.DATE: .6, PP_PLACEHOLDER.FOOTER: 4.4}.get(t, 11.3), 7.0, {PP_PLACEHOLDER.FOOTER: 4.5}.get(t, 1.45), .35)

L_title, L_only = prs.slide_layouts[0], prs.slide_layouts[5]
for ph in L_only.placeholders:
    i = ph.placeholder_format.type
    if i == PP_PLACEHOLDER.TITLE:
        place(ph, .6, .35, 12.1, .85); style(ph, 27, "tx2", True)
    elif i == PP_PLACEHOLDER.SLIDE_NUMBER:
        place(ph, 11.9, 6.98, .85, .35)
    else:
        ph._element.getparent().remove(ph._element)
for ph in L_title.placeholders:
    i = ph.placeholder_format.type
    if i == PP_PLACEHOLDER.CENTER_TITLE:
        place(ph, .9, 1.55, 11.5, 1.9); style(ph, 44, "bg1", True, anchor="b")
    elif i == PP_PLACEHOLDER.SUBTITLE:
        place(ph, .9, 3.75, 11.5, 2.7); style(ph, 18, "bg2", anchor="t")
    else:
        ph._element.getparent().remove(ph._element)
bg = L_title.background.fill
bg.solid(); bg.fore_color.theme_color = NIGHT
L_title.name, L_only.name = "Title (dark)", "Title only"


# ---------------------------------------------------------------- drawing helpers
def color(fmt, c):
    fmt.theme_color = c


def text(s, x, y, w, h, body, size=16, c=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         bullet=False, after=6, italic=False, font=None):
    """body: string or list of strings; '**lead** rest' makes the lead bold."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for a in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, a, 0)
    tf.vertical_anchor = anchor
    for k, line in enumerate([body] if isinstance(body, str) else body):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(after)
        if bullet:
            pr = p._p.get_or_add_pPr()
            pr.set("marL", str(Inches(.22))); pr.set("indent", str(-Inches(.22)))
            etree.SubElement(pr, qn("a:buChar")).set("char", "•")
        for j, part in enumerate(line.split("**")):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            f = r.font
            f.size = Pt(size); f.bold = bold or j % 2 == 1; f.italic = italic
            color(f.color, c)
            if font:
                f.name = font
    return tb


def box(s, x, y, w, h, fill=MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = min(.5, .1 / min(w, h))
    b.fill.solid(); color(b.fill.fore_color, fill)
    b.line.fill.background()
    st = b._element.find(qn("p:style"))
    if st is not None:
        b._element.remove(st)
    return b


def node(s, x, y, d, fill, label="", size=14):
    b = box(s, x, y, d, d, fill, MSO_SHAPE.OVAL)
    if label:
        tf = b.text_frame
        for a in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, a, 0)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = label; r.font.size = Pt(size); r.font.bold = True; color(r.font.color, WHITE)
    return b


def line(s, x1, y1, x2, y2, c, width=2.0, dash=False):
    l = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    st = l._element.find(qn("p:style"))
    if st is not None:
        l._element.remove(st)
    color(l.line.color, c); l.line.width = Pt(width)
    if dash:
        l.line.dash_style = 4
    return l


def callout(s, x, y, w, h, big, small, c=TEAL, bsize=40):
    box(s, x, y, w, h)
    text(s, x + .15, y + .08, w - .3, h * .55, big, bsize, c, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, font="+mj-lt")
    text(s, x + .15, y + h * .62, w - .3, h * .36, small, 14, INK, align=PP_ALIGN.CENTER)


def takeaway(s, body, y=6.2):
    box(s, .6, y, 12.13, .72, NIGHT)
    text(s, .85, y, 11.65, .72, body, 17, WHITE, anchor=MSO_ANCHOR.MIDDLE, after=0)


def table(s, x, y, w, rows, widths=None, size=14, rowh=.38, hi=()):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    tblPr = t._tbl.tblPr
    tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # no style, no grid
    if widths:
        for k, v in enumerate(widths):
            t.columns[k].width = Inches(w * v / sum(widths))
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(.1)
            cell.margin_top = cell.margin_bottom = Inches(.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            color(cell.fill.fore_color, NIGHT if i == 0 else (MIST if i % 2 == 0 or i in hi else WHITE))
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 or max(len(r_[j]) for r_ in rows[1:]) > 18 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = val
            r.font.size = Pt(size); r.font.bold = i == 0 or i in hi
            color(r.font.color, WHITE if i == 0 else (CORAL if i in hi else INK))
    return t


def chart(s, kind, x, y, w, h, data, title, colors, legend=True, labels=None, xt=None, yt=None, vmin=None, vmax=None):
    g = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data)
    ch = g.chart
    ch.font.size = Pt(12); ch.font.name = "+mn-lt"; color(ch.font.color, INK)
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    r = ch.chart_title.text_frame.paragraphs[0].runs[0]
    r.font.size = Pt(14); r.font.bold = True
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
    scatter = "XY" in str(kind)
    lines = "LINE" in str(kind)
    for k, ser in enumerate(ch.plots[0].series):
        c = colors[k % len(colors)]
        if scatter or lines:
            color(ser.format.line.fill.solid() or ser.format.line.color, c)
            ser.format.line.width = Pt(2.5)
            ser.smooth = False
            if ser.marker.style != XL_MARKER_STYLE.NONE:
                ser.marker.format.fill.solid(); color(ser.marker.format.fill.fore_color, c)
                color(ser.marker.format.line.color, c)
        else:
            ser.format.fill.solid(); color(ser.format.fill.fore_color, c)
            ser.invert_if_negative = False
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    color(va.major_gridlines.format.line.color, MIST)
    va.format.line.fill.background()
    ca.has_major_gridlines = False
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    for ax, t in ((ca, xt), (va, yt)):
        if t:
            ax.has_title = True
            ax.axis_title.text_frame.text = t
            ax.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    if labels:
        p = ch.plots[0]
        p.has_data_labels = True
        p.data_labels.number_format = labels
        p.data_labels.number_format_is_linked = False
        p.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        p.data_labels.font.size = Pt(11)
    return ch


def log_axes(ch):
    for ax in ch._chartSpace.iter(qn("c:valAx")):
        sc = ax.find(qn("c:scaling"))
        lb = etree.Element(qn("c:logBase")); lb.set("val", "10")
        sc.insert(0, lb)


def picture(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    return s.shapes.add_picture(path, Inches(x + (w - iw * k) / 2), Inches(y + (h - ih * k) / 2), Inches(iw * k), Inches(ih * k))


WHO = {"A": ("Hasini", TEAL), "B": ("Shikhar", GOLD), "C": ("Sreeteja", PLUM), "X": ("Backup", GREY)}
clock = [0]
sections = []


def mmss(t):
    return f"{t // 60}:{t % 60:02d}"


def notes(s, who, secs, body):
    head = f"PRESENTER: {WHO[who][0]}"
    if secs:
        head += f"  |  {mmss(secs)}  |  clock {mmss(clock[0])} - {mmss(clock[0] + secs)}"
        clock[0] += secs
    s.notes_slide.notes_text_frame.text = head + "\n\n" + body.strip()
    sections.append((len(prs.slides), WHO[who][0]))


def slide(title, who):
    s = prs.slides.add_slide(L_only)
    s.shapes.title.text = title
    # presenter chip and slide number
    name, c = WHO[who]
    node(s, .6, 7.08, .14, c)
    text(s, .84, 7.04, 3, .25, name, 12, GREY)
    tb = text(s, 11.9, 7.04, .83, .25, "", 12, GREY, align=PP_ALIGN.RIGHT)
    p = tb.text_frame.paragraphs[0]._p
    fld = etree.SubElement(p, qn("a:fld")); fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}"); fld.set("type", "slidenum")
    rp = etree.SubElement(fld, qn("a:rPr")); rp.set("lang", "en-US"); rp.set("sz", "1200")
    etree.SubElement(fld, qn("a:t")).text = str(len(prs.slides))
    return s


def dark(title, sub):
    s = prs.slides.add_slide(L_title)
    s.shapes.title.text = title
    s.placeholders[1].text = sub
    return s


# ================================================================ A: problem, network, Q4, rating baselines
s = dark("Hybrid Recommender",
         "AIM608 Networks and Semantics I  ·  IIIT Bangalore\n\n"
         "Hasini Yamsani (BT2024133)  ·  Shikhar Mutta (MT2025114)  ·  D. Sreeteja (BT2024160)\n"
         "Mentor: Bhoomika\n\n"
         "Github Link")
link = s.placeholders[1].text_frame.paragraphs[-1].runs[-1]
link.hyperlink.address = "https://github.com/shikhar-mutta/Hybrid-Recommender"
# keep the link in the text colour (the theme's link colour is unreadable on the dark slide)
link._r.rPr.hlinkClick.append(parse_xml(
    '<a:extLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:ext uri="{A12FA001-AC4F-418D-AE19-62706E023703}"><ahyp:hlinkClr xmlns:ahyp="http://schemas.microsoft.com/office/drawing/2018/hyperlinkcolor" val="tx"/></a:ext></a:extLst>'))
for k, c in enumerate((TEAL, GOLD, CORAL)):
    node(s, .9 + k * .75, .85, .34, c)
    if k:
        line(s, .9 + k * .75 - .41, 1.02, .9 + k * .75, 1.02, MIST, 1.5)
notes(s, "A", 15, "Introduce the team. Each of us owns some of the five questions: Q4 (Hasini), Q1 and Q5 (Shikhar), Q2 and Q3 (Sreeteja).")

acc = by_name("accuracy"); cold = by_name("cold")
s = slide("Problem: a ratings-only recommender cannot serve a new film", "A")
callout(s, .6, 1.4, 3.85, 1.45, "1.7%", "of user–film pairs have a rating", TEAL, 34)
callout(s, 4.74, 1.4, 3.85, 1.45, "62%", "of rated films have fewer than 5 ratings", GOLD, 34)
callout(s, 8.88, 1.4, 3.85, 1.45, "0", "ratings on a new release: CF cannot rank it", CORAL, 34)
text(s, .6, 3.15, 5.2, .35, "Idea: two kinds of evidence, one graph", 18, NIGHT, True)
text(s, .6, 3.6, 5.2, 2.4, ["**Ratings:** what users with similar taste liked. Silent on unrated films.",
                            "**Content:** what a film is about. Works for new films, ignores what people liked.",
                            "**We expected** the hybrid to win for users with few ratings, films with few ratings and films with none."], 15, bullet=True, after=9)
table(s, 6.15, 3.15, 6.58, [["five questions we answer", "presenter"], ["Q1  How accurate is each method?", "Shikhar"], ["Q2  Cold start: unrated films?", "Sreeteja"],
                            ["Q3  Mostly popular films?", "Sreeteja"], ["Q4  Do taste communities follow genres?", "Hasini"], ["Q5  Which content weight is best?", "Shikhar"]], [5, 1.7], 14, .45)
takeaway(s, "Goal: put users, films and content in one network and measure what the combination actually adds")
notes(s, "A", 75, """
- Ratings are very unevenly spread. Most films have a handful; some have none.
- State the question and the three expectations. Say now that two of them failed - shown later.
- Short answer: precision@10 0.174 (item-based CF) -> 0.184 (hybrid); on unrated films 3.4x the recall of chance.
Likely question: why not just use content? -> Content alone gets precision@10 of 0.003 on rated films.
""")

R, M, T = H.load_data()
cnt = R.groupby("i").size().values
bands = [("1", 1, 1), ("2–4", 2, 4), ("5–9", 5, 9), ("10–49", 10, 49), ("50+", 50, 10**9)]
ui = R.groupby("u").size().values
C = H.knn_graph(np.load("results/emb.npy"), 20)
s = slide("Data and degree distribution: sparse and very skewed", "A")
d = XyChartData()
for name, deg in (("users (ratings)", ui), ("films (ratings)", cnt), ("films (content)", np.diff(C.indptr))):
    se = d.add_series(name)
    v = np.sort(deg[deg > 0]); vals = np.unique(v)
    vals = vals[np.unique(np.linspace(0, len(vals) - 1, 70).astype(int))]
    for x in vals:
        se.add_data_point(float(x), float((v >= x).mean()))
ch = chart(s, XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, .6, 1.45, 7.0, 4.55, d, "Fraction of nodes with degree ≥ d (log–log)", [TEAL, GOLD, CORAL], True, None, "degree d", None, 0.0001, 1)
log_axes(ch)
b = N["degrees"]
table(s, 7.95, 1.5, 4.78, [["MovieLens latest-small", "count"], ["users", f"{R.u.nunique():,}"], ["films in catalogue", f"{len(M):,}"],
                          ["ratings (0.5–5 stars)", f"{len(R):,}"], ["tag applications", f"{len(T):,}"]], [3, 1.4], 14, .4)
text(s, 7.95, 3.75, 4.78, 2.3, [f"**Films:** median {b['film_median']:.0f} ratings, maximum {b['film_max']}",
                               f"**Users:** median {b['user_median']}, range {b['user_min']} to {b['user_max']:,}",
                               f"**Top 10% of films** hold {b['top10_share']:.0%} of all ratings",
                               f"**Assortativity {N['assortativity']['ratings']:.2f}:** high-degree nodes link to low-degree ones",
                               "A film is **liked** if rated 4 or more"], 14, bullet=True, after=5)
takeaway(s, "For us: popular films will dominate any method that follows rating edges")
notes(s, "A", 60, """
- Source: GroupLens, Harper & Konstan 2015. Every user has at least 20 ratings; films have no such floor.
- Tags exist for only about 1,600 films, so many film descriptions are thin.
- Heavy tail on all three curves. We did not fit a power law, so do not call it scale-free.
""")

s = slide("The network: users, films and content in one graph", "A")
box(s, .6, 1.45, 6.3, 4.55)
users = [(1.15, 2.05), (1.15, 3.45), (1.15, 4.85)]
films = [(4.0, 1.75), (4.0, 3.05), (4.0, 4.35)]
for u, f in ((0, 0), (0, 1), (1, 1), (2, 1), (2, 2)):
    line(s, users[u][0] + .65, users[u][1] + .32, films[f][0], films[f][1] + .32, GOLD, 2.5)
line(s, 4.65, 2.07, 5.9, 3.55, CORAL, 2.5, True); line(s, 4.65, 3.37, 5.9, 3.7, CORAL, 2.5, True); line(s, 4.65, 4.67, 5.9, 3.9, CORAL, 2.5, True)
for k, (x, y) in enumerate(users):
    node(s, x, y, .65, TEAL, f"u{k+1}")
for k, (x, y) in enumerate(films):
    node(s, x, y, .65, NIGHT, f"f{k+1}")
node(s, 5.9, 3.4, .65, CORAL, "new")
text(s, .85, 5.45, 2.8, .4, "— rating edge (weight = stars)", 13, GOLD, True)
text(s, 4.0, 5.2, 2.8, .65, "- - content edge (weight = cosine similarity)", 13, CORAL, True)
table(s, 7.3, 1.45, 5.43, [["", "definition"],
                           ["Nodes", "610 users, 9,742 films"],
                           ["Rating edge", "user – film, weighted by rating"],
                           ["Content edge", "film – film if among the 20 most similar of the other"],
                           ["Direction", "undirected; weights become walk probabilities"]], [1.4, 4], 14, .5)
text(s, 7.3, 4.2, 5.4, .35, "Why this model", 18, NIGHT, True)
text(s, 7.3, 4.62, 5.4, 1.5, ["Keeps who rated what (no early projection)", "One walk uses both kinds of evidence, balanced by one number λ",
                              "An unrated film is no longer isolated", "k = 20 keeps content edges sparse"], 14, bullet=True, after=3)
takeaway(s, "Content edges give a film with no ratings a path to every user")
notes(s, "A", 60, """
- Walk through the picture: the red 'new' film has no gold edge, only dashed ones.
- Cost of our choice: a low rating still creates an edge, only a weaker one.
Likely question: why not project onto films first? -> projection loses who rated what and makes a dense graph.
""")

nb = tex("network_basics")
sp_ = N["spectrum"]; cl = N["clustering"]
s = slide("Paths and spectrum: content edges add shortcuts", "A")
rows = [["measure"] + nb[0][1:]] + [["spectral gap λ₂" if r[0] == "spectral gap" else r[0]] + r[1:] for r in nb[1:]]
table(s, .6, 1.45, 7.9, rows, [2.4, 1.3, 1.3, 1.3], 14, .45, hi=(7, 8, 9))
text(s, 8.9, 1.55, 3.85, 4.45, ["**Ratings graph:** 19 components; 18 films have no rating at all",
                               "**Hybrid:** connected; average path 3.39 → 2.66, diameter 6 → 4",
                               f"**Content clustering** {cl['content']:.3f} vs. {cl['degree_preserving_random']:.3f} in a degree-matched random graph",
                               "**Laplacian λ₂:** small means a bottleneck and slow mixing of a walk",
                               f"A small dose of content raises λ₂ of the rating graph {sp_['ratings']['gap']:.2f} → {sp_['hybrid']['gap']:.2f}"], 15, bullet=True, after=12)
takeaway(s, "Almost everything is a few steps away, so ranking must come from path weights, not reachability")
notes(s, "A", 65, """
- Paths are exact, on the largest component. lambda2 is the second-smallest eigenvalue of the normalised Laplacian (not our mixing weight lambda).
- Content graph alone also has diameter 6; only the combination drops to 4.
- Cheeger inequality links lambda2 to the best cut. The hybrid here is an undirected stand-in with 10% content weight.
- Ratings graph is bipartite, so it has no triangles.
""")

cen = tex("centrality"); cc = N["centrality"]; rm = N["removal"]; sparse = N["sparsify"]
s = slide("Centrality and robustness: popular films are the hubs", "A")
table(s, .6, 1.45, 6.4, [["PageRank, rating graph [ratings]", "Betweenness, content graph [ratings]"]] +
      [[r[0].replace(", The", ""), r[1].replace(", The", "")] for r in cen[1:]], [1.2, 1], 13, .42)
text(s, .6, 4.2, 6.4, 1.85, [f"**PageRank ≈ popularity:** Spearman {cc['spearman_pagerank_degree']:.2f} with number of ratings",
                            f"**Content bridges are obscure** short titles (Spearman with popularity {cc['spearman_content_betweenness_popularity']:.2f})",
                            "**Thin ratings to 25%:** precision@10 item-CF " + f"{sparse[-1]['item_cf']:.3f}, walk {sparse[-1]['walk']:.3f}, hybrid {sparse[-1]['hybrid']:.3f}"], 14, bullet=True, after=7)
d = CategoryChartData(); d.categories = [f"{f:.0%}" for f in rm["ratings"]["fractions"]]
d.add_series("ratings, hubs first", rm["ratings"]["hubs"]); d.add_series("ratings, random", rm["ratings"]["random"]); d.add_series("hybrid, hubs first", rm["hybrid"]["hubs"])
chart(s, XL_CHART_TYPE.LINE_MARKERS, 7.25, 1.45, 5.48, 4.6, d, "Largest component after removing nodes", [CORAL, GOLD, TEAL], True, None, "nodes removed", None, 0, 1.05)
takeaway(s, "Popular films are the hubs; with sparse ratings the walk holds up far better than item-CF")
assert min(r["kept"] for r in sparse) == sparse[-1]["kept"] == .25
notes(s, "A", 90, """
- PageRank on the rating graph is nearly a popularity count -> why the plain walk recommends popular films.
- 'O', 'W.', 'Tag' also have very high content degree. That short text causes this is a hypothesis, not tested.
- Betweenness is estimated from 1,000 source nodes.
- Robustness is connectivity only. Remove 1% of hubs: 54% stays connected; removing 30% at random leaves 88%. Hybrid keeps over 99%.
- The hybrid stays above the walk at every thinning level but the margin shrinks 0.010 -> 0.003.
""")

u = N["users"]
s = slide("Q4  Communities of taste differ in genre mix, but not sharply", "A")
picture(s, "report/figs/fig_communities.png", .6, 1.4, 7.9, 4.6)
text(s, 8.9, 1.55, 3.85, 4.45, [f"**Method:** project onto users (15 nearest by mean-centred ratings), Louvain; genres never used",
                                f"**{u['louvain_communities']} communities**, modularity {u['modularity']:.2f}",
                                "**Genre differences** are far beyond random relabelling (z = 20.7, p = 5·10⁻⁴)",
                                "**e.g.** C1 Western and War, C3 Film-Noir and Horror",
                                f"**Not one genre each:** dominant-genre NMI only 0.066; spectral vs. Louvain NMI {u['nmi_spectral_louvain']:.2f}"], 15, bullet=True, after=10)
takeaway(s, "Taste follows genre through secondary genres: almost everyone's top genre is Drama or Comedy")
notes(s, "A", 75, """
- Colour = log2 lift of genre share in the community vs. all users.
- Permutation test: 2,000 relabellings keeping community sizes.
- No clear eigengap at six in the user projection: real but soft communities.
""")

s = slide("The baselines on ratings: popularity and item-based CF", "A")
for x, h, c, body in ((.6, "Popularity  (baseline)", GOLD, ["Score of a film = its number of training ratings", "No similarity, no personalisation: same order for everyone",
                                                           "The simple model that anything more advanced must beat"]),
                      (6.75, "Item-based collaborative filtering", TEAL, ["Project the user–film graph onto films", "Two films are similar if the same users rated them: cosine of their rating columns",
                                                           "Score = sum of similarities to the films the user liked"])):
    box(s, x, 1.5, 5.98, 3.0)
    text(s, x + .25, 1.7, 5.5, .45, h, 20, c, True)
    text(s, x + .25, 2.35, 5.5, 2.05, body, 15, bullet=True, after=10)
text(s, .6, 4.8, 12.1, .35, "Fair comparison", 18, NIGHT, True)
text(s, .6, 5.22, 12.1, .85, ["Same hidden ratings for every method. Films a user already rated are never recommended.",
                              "Cosine rather than raw co-rating counts, which would favour popular films."], 15, bullet=True, after=4)
takeaway(s, "Both use ratings only, so neither can say anything about a film nobody has rated")
notes(s, "A", 60, """
- Item-based CF follows Linden, Smith & York 2003.
Likely question: why popularity as baseline and not random? -> it is the simplest useful recommender; random is only a chance reference in cold start.
Hand over to Shikhar.
""")

# ================================================================ B: walk, content edges, hybrid, Q1, Q5
s = slide("Random walk with restart: personalised PageRank per user", "B")
box(s, .6, 1.45, 12.13, .95)
text(s, .85, 1.45, 11.6, .95, "r  ←  (1 − c) · P · r  +  c · eᵤ          follow an edge with probability 1 − c, jump back to user u with probability c", 17, NIGHT, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
picture(s, "report/figs/fig_warmup.png", .6, 2.65, 8.2, 3.35)
text(s, 9.15, 2.75, 3.6, 3.25, ["**Warm-up:** user 105, ratings graph, c = 0.15",
                                "**Converges** geometrically at rate 1 − c",
                                "**Matches** the exact solve (to 5·10⁻¹⁵) and a simulated walker (Spearman 0.95)",
                                "**Sensible:** the 30 most visited users rate the top-10 films 3.81 vs. 3.11 for random unseen ones"], 14, bullet=True, after=9)
takeaway(s, "Three independent ways give the same ranking, so we trust the implementation")
notes(s, "B", 65, """
- Exact solution: r = c (I - (1-c)P)^-1 e_u. Too costly for all users, so power iteration.
- P is column-stochastic; edge weight = rating.
- The warm-up uses c = 0.15; the tuned value for recommendation is 0.7.
Likely question: why restart? -> without it every user converges to the same stationary vector (degree).
""")

s = slide("Content similarity: embeddings turn film text into edges", "B")
text(s, .6, 1.45, 12.1, .4, "“title. Genres: … Tags: …”  →  all-MiniLM-L6-v2 (384 dimensions)  →  cosine  →  20 nearest films", 18, NIGHT, True)
table(s, .6, 2.05, 12.13, [["film", "nearest content neighbours (cosine)"],
                           ["Toy Story (1995)", "Toy Story 3 (.88), Toy Story 2 (.85), Toys (.82), A Bug's Life (.82), Shrek (.77)"],
                           ["3 Idiots (2009)", "The Idiots (.88), Smart People (.81), Idiots and Angels (.80), Guess Who (.79)"],
                           ["Like Stars on Earth (2007)", "O (.80), Ju Dou (.79), W. (.78), L.I.E. (.77), Solas (.77)"]], [3, 9], 15, .5)
callout(s, .6, 4.35, 3.85, 1.65, "0.63 vs 0.17", "genre overlap: nearest neighbour vs. random pair", TEAL, 30)
callout(s, 4.74, 4.35, 3.85, 1.65, "20", "content edges chosen per film (k nearest)", CORAL, 36)
callout(s, 8.88, 4.35, 3.85, 1.65, "≈1,600", "films have user tags; many descriptions are thin", GOLD, 32)
takeaway(s, "Embeddings capture subject well, not how much a film is liked; with thin text, titles mislead")
notes(s, "B", 55, """
- 3 Idiots has no tags, so it is matched on the word 'idiots'. Honest limitation.
""")

s = slide("Hybrid RWR: one walk, with a dial λ", "B")
node(s, 5.9, 1.65, 1.5, NIGHT, "film", 18)
node(s, 1.4, 1.65, 1.5, TEAL, "user", 18)
node(s, 10.4, 1.65, 1.5, CORAL, "similar\nfilm", 16)
line(s, 2.9, 2.4, 5.9, 2.4, GOLD, 4); line(s, 7.4, 2.4, 10.4, 2.4, CORAL, 4, True)
text(s, 2.9, 1.9, 3.0, .35, "rating edge: 1 − λ", 16, GOLD, True, PP_ALIGN.CENTER)
text(s, 7.4, 1.9, 3.0, .35, "content edge: λ", 16, CORAL, True, PP_ALIGN.CENTER)
text(s, .6, 3.35, 12.1, .4, "λ = 0 is the ratings-only walk.  A film with no ratings always uses content edges (λ = 1).", 17, NIGHT, True, PP_ALIGN.CENTER)
table(s, .6, 3.95, 12.13, [["compared with", "what it uses", "role"],
                           ["Popularity", "rating counts only", "baseline to beat"],
                           ["Item-based CF", "cosine between films' rating columns", "ratings alone"],
                           ["RWR (ratings only)", "walk on the user–film graph", "ratings alone"],
                           ["Content only", "film embedding vs. user's liked-film profile", "content alone"]], [3, 6, 3], 14, .4)
takeaway(s, "Hybrid minus ratings-only walk is exactly what the content edges add")
notes(s, "B", 70, """
- Films the user already rated are removed from the list.
- Only a user node follows rating edges; only film nodes choose with lambda.
- Cold film: gets probability from content neighbours and passes it back.
- Item-CF uses cosine not raw co-rating counts, which would favour popular films.
""")

s = slide("Protocol: hide ratings first, then build the graph", "B")
steps = [("1  Split", "Hide 20% of each user's ratings", TEAL), ("2  Build", "Graphs, similarities, counts, profiles from the other 80%", GOLD),
         ("3  Tune", "c and λ on 15% of training", PLUM), ("4  Test", "precision, recall, NDCG @10; mean of 3 splits", CORAL)]
for k, (h, t_, c) in enumerate(steps):
    x = .6 + k * 3.1
    box(s, x, 1.55, 2.8, 2.1)
    text(s, x + .2, 1.75, 2.4, .45, h, 22, c, True)
    text(s, x + .2, 2.35, 2.4, 1.2, t_, 16)
table(s, .6, 4.05, 12.13, [["experiment", "set-up"],
                           ["Warm accuracy", "relevant = hidden films rated 4 or more; about 600 users"],
                           ["Cold start", "all ratings of 365 films (10% of those with ≥ 5) hidden; rank only these films"],
                           ["Paired comparisons", "per user, averaged over splits; 95% bootstrap intervals, not corrected"]], [3, 9], 15, .45)
takeaway(s, "Chosen on validation: c = 0.7 and λ = 0.1.  k = 20; accuracy changes little for k = 5–40, but c matters")
notes(s, "B", 55, """
- One exception to 'no leakage': film text uses all tags. Sreeteja shows we checked it.
- Sensitivity, precision@10: c = 0.15/0.3/0.5/0.7/0.85 gives .154/.166/.176/.184/.168; k = 5/10/20/40 gives .177/.186/.184/.181.
- The test set is never used for tuning; the lambda sweep on test is analysis only.
""")

s = slide("Q1  Accuracy: the hybrid is slightly ahead", "B")
names = ["Popularity", "Item-based CF", "RWR (ratings only)", "Content only (profile)", "Hybrid RWR"]
table(s, .6, 1.5, 12.13, [["mean ± s.d., 3 splits", "precision@10", "recall@10", "NDCG@10"]] +
      [[m.replace(" (profile)", "")] + acc[m][:3] for m in names], [4.4, 2.5, 2.5, 2.5], 15, .46, hi=(5,))
text(s, .6, 4.5, 6.0, 1.6, ["**Hybrid vs. walk:** +0.010 (+5.8%), positive in each of 3 splits",
                            "**Hybrid vs. item-CF:** +0.010, interval [0.003, 0.017]"], 15, bullet=True, after=9)
text(s, 6.85, 4.5, 5.9, 1.6, ["**Popularity baseline:** 0.119, well below item-CF, walk and hybrid",
                             "**Content only** is nearly useless on rated films (0.003)"], 15, bullet=True, after=9)
takeaway(s, "The content gain is real but small, about the size of two split-to-split standard deviations")
notes(s, "B", 70, """
- Split-to-split s.d. of the level is about 0.005. Gains per split: +0.008, +0.009, +0.014.
- The baseline is popularity: no similarity, no personalisation.
Likely question: why is precision so low? -> only 20% of a user's ratings are hidden, and unrated is counted as wrong.
""")

lam = tex("lambda")[1:]
s = slide("Q5  Weight of content: accuracy peaks at λ = 0.1", "B")
for x, ttl, col, c in ((.6, "Rated films: precision@10", 1, TEAL), (6.75, "Unrated films: recall@10", 4, CORAL)):
    d = CategoryChartData(); d.categories = [r[0] for r in lam]
    d.add_series(ttl, [num(r[col]) for r in lam])
    chart(s, XL_CHART_TYPE.LINE_MARKERS, x, 1.45, 5.98, 3.75, d, ttl, [c], False, None, "content weight λ", None, 0)
text(s, .6, 5.35, 5.9, .75, "0.174 at λ = 0 → **0.184 at 0.1** → 0.099 at 0.3: the walk leaks into obscure look-alike films", 15)
text(s, 6.75, 5.35, 5.9, .75, "0.030 at λ = 0 (chance) → **0.088 at 0.02**, then flat", 15)
takeaway(s, "One setting, λ ≈ 0.1, is near-best for both warm and cold films")
notes(s, "B", 65, """
- Peak is at 0.1 in all three splits; flat from 0.05 to 0.15.
- x-axis is categorical, spacing is not to scale.
- Robustness: c matters a lot, k hardly (numbers in the protocol notes).
""")

g = tex("activity_gain")[1:]
act = tex("activity")
s = slide("Expectation 1 failed: no extra help for less active users", "B")
d = CategoryChartData(); d.categories = ["G1 fewest", "G2", "G3", "G4 most"]
d.add_series("precision@10 gain", [num(r[1]) for r in g])
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, .6, 1.45, 5.6, 4.55, d, "Hybrid minus ratings-only walk, by user activity", [TEAL], False, "+0.000", None, None, 0, .02)
table(s, 6.6, 1.55, 6.13, [["group", "training ratings", "gain, 95% interval", "relative"]] +
      [[f"G{k+1}", re.search(r"users, ([\d-]+) ratings", r[0]).group(1), r[1], r[2]] for k, r in enumerate(g)], [1.1, 1.7, 2.6, 1.0], 13, .5)
text(s, 6.6, 4.25, 6.1, 1.75, ["In absolute terms the gain is **smallest for G1** and its interval includes zero",
                               "Relative to the walk it is about **5–7% in every group** (a view we added after seeing the scales)",
                               "Every user has at least 20 ratings: this says nothing about brand-new users"], 15, bullet=True, after=8)
takeaway(s, "Content helps by a similar proportion everywhere, not especially the sparse users")
notes(s, "B", 65, """
- We wrote the expectation down before running this comparison.
- G1 - G4 difference in gain: -0.012 [-0.020, -0.004].
- Against item-CF the hybrid clearly wins only in precision@10 for G4.
- G1-G4 are user quartiles by number of training ratings.
- lambda was tuned for all users together.
""")

it = tex("items")[1:]
s = slide("Expectation 2 failed: wins are on popular films", "B")
table(s, .6, 1.5, 12.13, [["training ratings of the hidden film", "hidden liked", "Item CF", "Walk", "Content", "Hybrid"]] +
      [[r[0].replace("-", "–"), f"{int(r[1]):,}", r[3], r[4], r[5], r[6]] for r in it], [3.9, 1.7, 1.6, 1.6, 1.6, 1.6], 15, .52)
text(s, .6, 4.25, 12.1, .3, "recall@10, ranked against the whole catalogue", 12, GREY)
for k, (big, small, c) in enumerate((("10–49", "ratings: item-CF clearly finds more than the hybrid", CORAL), ("50+", "ratings: the only band where the hybrid beats both alone", TEAL), ("0 of 935", "unrated liked films reach a top 10 from the full catalogue", GOLD))):
    callout(s, .6 + k * 4.14, 4.65, 3.85, 1.4, big, small, c, 30)
takeaway(s, "New films win only on a separate shelf; in one mixed list rated films take every place")
notes(s, "B", 55, """
- About 59% of hidden liked films have fewer than 50 training ratings; no method retrieves many.
- Of about 180 extra hits from content edges, about 150 are on films with 50+ ratings.
- A real system would need e.g. reserved slots for new films. We have not tested that.
Hand over to Sreeteja.
""")

# ================================================================ C: content only, Q2, Q3, demo, findings
tg = tex("tags")[1:]
s = slide("Content only: what film text can do on its own", "C")
text(s, .6, 1.45, 5.9, .35, "The model", 20, NIGHT, True)
text(s, .6, 1.95, 5.9, 2.0, ["User profile = rating-weighted mean embedding of the films the user liked",
                             "Score = cosine between a film and that profile; no graph, no other users",
                             "Can score any film, including one with no ratings"], 15, bullet=True, after=9)
callout(s, .6, 4.15, 2.85, 1.85, "0.003", "precision@10 on rated films", CORAL, 32)
callout(s, 3.6, 4.15, 2.9, 1.85, "2.3×", "lift when picking users for a cold film", GOLD, 32)
text(s, 7.0, 1.45, 5.7, .35, "Do tags leak the test ratings?", 20, NIGHT, True)
table(s, 7.0, 1.95, 5.73, [["hybrid", "all tags", "removed"]] + [[r[0], r[3], r[4]] for r in tg], [2.8, 1.3, 1.3], 14, .46)
text(s, 7.0, 4.4, 5.73, 1.6, ["We removed tags attached to hidden ratings and all tags of cold films, re-embedded and re-ran",
                             "Surprise: content only ranks cold films **better without** tags"], 14, bullet=True, after=8)
takeaway(s, "Weak alone on rated films; the hybrid conclusions do not rest on the tags")
notes(s, "C", 55, """
- Content only recommends obscure films with similar text that few users rated.
- We have not established why content only improves without tags (0.023 -> 0.035 precision). Do not guess.
- Hyper-parameters stayed as tuned with all tags.
""")

cd = by_name("cold")
cm = [("Random", "Random"), ("Item-based CF", "Item CF"), ("RWR (ratings only)", "Walk"), ("Content only (profile)", "Content"), ("Hybrid RWR", "Hybrid")]
s = slide("Q2  Cold start: the hybrid does best on unrated films", "C")
for x, ttl, col, c, fmt in ((.6, "Films for a user: recall@10", 1, TEAL, "0.000"), (6.75, "Users for a film: lift over chance", 4, GOLD, "0.0")):
    d = CategoryChartData(); d.categories = [b for _, b in cm]
    d.add_series(ttl, [num(cd[a][col]) for a, _ in cm])
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, x, 1.45, 5.98, 3.85, d, ttl, [c], False, fmt, None, None, 0)
text(s, .6, 5.45, 12.1, .65, "Hybrid: precision@10 0.057 vs. 0.021 for random. Item-CF and the ratings walk score unrated films no better than chance. Anchor check: 75% of Toy Story 4's top-20 users liked a Toy Story film, vs. 28% of all users.", 15)
takeaway(s, "Without content, collaborative methods stay at chance; the hybrid’s recall is 3.4× chance")
notes(s, "C", 60, """
- Set-up: 365 films with all ratings hidden; each user ranks only those.
- Spread over splits is large for the hybrid (0.088 +/- 0.024). Say so.
- Content only helps a little here; adding ratings through the walk helps much more.
Likely question: why is item-CF not exactly zero? -> all its scores tie at zero, so the order is arbitrary = chance.
""")

pop = by_name("popularity")
pm = [("Popularity", "Popularity"), ("RWR (ratings only)", "Walk"), ("Item-based CF", "Item CF"), ("Hybrid RWR", "Hybrid"), ("Content only (profile)", "Content")]
s = slide("Q3  Popularity: accurate methods favour popular films", "C")
table(s, .6, 1.5, 7.9, [["method", "precision@10", "outside top 10%", "catalogue coverage"]] +
      [[b, f"{num(pop[a][0]):.3f}", f"{num(pop[a][1]):.1%}", f"{num(pop[a][2]):.1%}"] for a, b in pm], [2.6, 1.6, 1.8, 1.8], 15, .55, hi=(4,))
text(s, 8.9, 1.6, 3.85, 4.4, ["The plain walk puts **0%** of its recommendations in the long tail",
                              "Its stationary mass grows with degree",
                              "Content edges move a little into the tail: **3.4%** for the hybrid",
                              "More content gives more novelty, but accuracy falls sharply",
                              "Content only reaches the tail but is inaccurate on rated films"], 15, bullet=True, after=11)
takeaway(s, "Every method that is accurate on rated films stays mostly with popular films")
notes(s, "C", 45, """
- Data itself is concentrated (60% of ratings on 10% of films), so recommending popular films is partly correct.
- Offline evaluation cannot reward a good film the user never saw.
""")

s = slide("Demo: compare methods, then add an unrated film", "C")
for k, (h, t_) in enumerate((("Pick user 105", "liked 3 Idiots and Taare Zameen Par"), ("Compare side by side", "blockbusters from popularity, CF and walks; 1–8-rating films from content"),
                             ("Add Toy Story 4", "CF reaches 0 users, the hybrid all 610"), ("Move λ", "from ratings only to content only and watch the list change"))):
    y = 1.5 + k * 1.14
    node(s, .6, y + .08, .55, GOLD, str(k + 1), 18)
    text(s, 1.35, y + .02, 3.7, .35, h, 18, NIGHT, True)
    text(s, 1.35, y + .42, 3.7, .65, t_, 14)
picture(s, "presentation/shots/demo_side_by_side.png", 5.35, 1.45, 7.4, 4.6)
takeaway(s, "Live demo:  ./run.sh api  and  ./run.sh web  →  http://localhost:5173")
notes(s, "C", 180, """
BEFORE THE TALK: start ./run.sh api and ./run.sh web, open the Demo tab, run 'Add film' once so the model is loaded.
1. Click 'User 105'. Show favourites.
2. Side-by-side lists: point at 'long tail' labels.
3. Preset Toy Story 4 -> 'Add film & recommend to users'. Show content neighbours, then top users.
4. Try John Wick, or a film the audience suggests. Then the lambda slider.
If anything fails, use the two backup screenshot slides.
""")

s = slide("Findings: does the hybrid win where we expected?", "C")
table(s, .6, 1.5, 12.13, [["where we expected a win", "outcome", "evidence"],
                           ["Users with few ratings", "Not supported", "gain is about 5–7% in every activity group"],
                           ["Films with few ratings", "Not supported", "hybrid wins on films with 50+ ratings"],
                           ["Films with no ratings", "Supported on a separate shelf", "3.4× chance recall; none reach the full-catalogue top 10"]], [3.2, 3.2, 5.7], 15, .55)
text(s, .6, 4.05, 12.1, .35, "What surprised us", 20, NIGHT, True)
text(s, .6, 4.55, 12.1, 1.5, ["Unrated films never reach the main top 10, although they are ranked well among themselves",
                              "The top betweenness films in the content graph are obscure, very short titles",
                              "With a quarter of the ratings, item-CF collapsed while the walk held up"], 16, bullet=True, after=8)
takeaway(s, "Combining adds a small accuracy gain on rated films and a way to rank films that have no ratings")
notes(s, "C", 55, "The failed expectations are a result, not an apology.")

s = slide("Our own contribution, limitations and next steps", "C")
for k, (h, t_, c) in enumerate((("Question", "For which users and which films does combining ratings and content beat each alone? Expectations stated, then tested.", TEAL),
                                ("Method", "Paired comparisons by activity and popularity, tag-leakage check, rating thinning, cold start in both directions, permutation test.", GOLD),
                                ("Interpretation", "Rating edges carry the accuracy. Content edges mainly add routes: shorter paths, a connected graph, rankable new films.", CORAL))):
    x = .6 + k * 4.14
    box(s, x, 1.45, 3.85, 2.2)
    text(s, x + .2, 1.6, 3.45, .4, h, 19, c, True)
    text(s, x + .2, 2.08, 3.45, 1.5, t_, 14)
text(s, .6, 3.95, 6.1, .35, "Limitations", 18, NIGHT, True)
text(s, .6, 4.4, 6.1, 1.7, ["Small data: differences below about 0.01 need care", "Short film text; many films have no tags",
                            "Unrated hidden films count as wrong; offline only", "Coarse tuning; one λ for all; intervals uncorrected"], 14, bullet=True, after=3)
text(s, 7.15, 3.95, 5.6, .35, "Next", 18, NIGHT, True)
text(s, 7.15, 4.4, 5.6, 1.7, ["Reserve list places for new films and measure the cost", "Richer text (25M tag genome, plots)", "Let λ depend on user group or film rating count"], 14, bullet=True, after=6)
takeaway(s, "The most useful next step: a rule that gets new films into the main list")
notes(s, "C", 60, "Say the contribution in your own words. Pick two limitations to say aloud.")

s = slide("Contributions: questions and methods divided among three", "C")
table(s, .6, 1.55, 12.13, [["member", "main questions", "methods", "also", "slides"],
                          ["Hasini Yamsani\nBT2024133", "Q4 communities of taste", "Popularity baseline\nItem-based CF", "Problem, data, network model and analysis", "1–8"],
                          ["Shikhar Mutta\nMT2025114", "Q1 accuracy\nQ5 weight of content", "RWR\nHybrid RWR", "Content edges, protocol, users by activity, films by popularity, web app and API", "9–16"],
                          ["D. Sreeteja\nBT2024160", "Q2 cold start\nQ3 popularity", "Content only", "Tag-leakage check, live demo, findings, limitations", "17–24"]], [2.4, 2.7, 2.3, 3.8, .9], 15, 1.15).rows[0].height = Inches(.5)
notes(s, "C", 20, "One sentence: who owns which questions and methods.")

s = slide("GenAI tools, libraries, data and papers", "C")
box(s, .6, 1.45, 12.13, .9, MIST)
text(s, .85, 1.45, 11.65, .9, "**GenAI:** Claude Code (Anthropic, Claude Sonnet 5.5) helped write the code, notebook, web interface, analyses, report and these slides.", 16, anchor=MSO_ANCHOR.MIDDLE)
table(s, .6, 2.6, 5.9, [["library", "used for"], ["NumPy, SciPy", "sparse walk, paths, eigenvalues"], ["pandas", "data and tables"], ["NetworkX", "network measures, Louvain"],
                         ["scikit-learn", "spectral clustering, NMI"], ["sentence-transformers", "film embeddings"], ["Matplotlib, python-pptx", "figures, slides"], ["React, Vite, Recharts, d3-force", "web interface"]], [3, 3], 13, .38)
text(s, 6.9, 2.6, 5.85, .35, "Data and papers", 18, NIGHT, True)
text(s, 6.9, 3.05, 5.85, 3.0, ["MovieLens latest-small: Harper & Konstan 2015", "Item-to-item CF: Linden, Smith & York 2003", "Random walks for recommendation: Fouss et al. 2007",
                              "PageRank: Page et al. 1999", "Sentence-BERT: Reimers & Gurevych 2019", "Louvain: Blondel et al. 2008", "Betweenness: Freeman 1977;  small world: Watts & Strogatz 1998", "Assortativity: Newman 2002;  robustness: Albert et al. 2000",
                              "Spectral clustering: von Luxburg 2007"], 13, bullet=True, after=2)
takeaway(s, "Thank you. Ratings carry the accuracy; content adds the routes. Questions?")
notes(s, "C", 25, "Declare the GenAI use plainly, then close and invite questions.")

# ================================================================ backup
s = slide("Backup: demo, one user across methods", "X")
picture(s, "presentation/shots/demo_side_by_side.png", .6, 1.35, 12.13, 5.55)
notes(s, "X", 0, "Use if the live demo fails.")
s = slide("Backup: demo, adding a film with no ratings", "X")
picture(s, "presentation/shots/demo_new_film.png", .6, 1.35, 12.13, 5.55)
notes(s, "X", 0, "Use if the live demo fails.")
assert clock[0] == 25 * 60, mmss(clock[0])
assert len(prs.slides) == 26
os.makedirs("presentation", exist_ok=True)
prs.save("presentation/hybrid_recommender.pptx")
print("saved", len(prs.slides), "slides; talk time", mmss(clock[0]))
for who in ("Hasini", "Shikhar", "Sreeteja"):
    n = [i for i, w in sections if w == who]
    print(who, n[0], "-", n[-1], len(n), "slides")
