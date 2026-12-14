"""Small helpers to write the Word documents (report and viva guide)."""

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BLUE = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x55, 0x55)


def shade(cell, colour):
    properties = cell._tc.get_or_add_tcPr()
    element = OxmlElement("w:shd")
    element.set(qn("w:val"), "clear")
    element.set(qn("w:color"), "auto")
    element.set(qn("w:fill"), colour)
    properties.append(element)


def add_field(paragraph, instruction, placeholder=""):
    """Insert a Word field such as PAGE or TOC."""
    run = paragraph.add_run()
    for kind, value in [("begin", None), (None, instruction), ("separate", None), (None, None), ("end", None)]:
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        elif value is not None:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = value
        else:
            element = OxmlElement("w:t")
            element.text = placeholder
        run._r.append(element)


class Writer:
    def __init__(self, margin_cm=2.0, size=10.5):
        self.doc = Document()
        self.figures = 0
        self.tables = 0
        section = self.doc.sections[0]
        section.page_height, section.page_width = Cm(29.7), Cm(21.0)
        section.top_margin = section.bottom_margin = Cm(1.8)
        section.left_margin = section.right_margin = Cm(margin_cm)
        self.width_cm = 21.0 - 2 * margin_cm

        normal = self.doc.styles["Normal"]
        normal.font.name = "Calibri"
        normal.font.size = Pt(size)
        normal.paragraph_format.space_after = Pt(5)
        normal.paragraph_format.line_spacing = 1.08
        for name, points, before in [("Heading 1", 15, 12), ("Heading 2", 12, 8)]:
            style = self.doc.styles[name]
            style.font.name = "Calibri"
            style.font.size = Pt(points)
            style.font.color.rgb = BLUE
            style.paragraph_format.space_before = Pt(before)
            style.paragraph_format.space_after = Pt(4)
            style.paragraph_format.keep_with_next = True

    def page_numbers(self):
        section = self.doc.sections[0]
        section.different_first_page_header_footer = True
        paragraph = section.footer.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_field(paragraph, "PAGE", "1")

    def heading(self, text, level=1):
        return self.doc.add_heading(text, level=level)

    def text(self, text="", bold=False, italic=False, size=None, align=None, colour=None, space_after=None):
        """A paragraph. Parts written **like this** become bold."""
        paragraph = self.doc.add_paragraph()
        for number, part in enumerate(text.split("**")):
            run = paragraph.add_run(part)
            run.bold = bold or number % 2 == 1
            run.italic = italic
            if size:
                run.font.size = Pt(size)
            if colour:
                run.font.color.rgb = colour
        if align == "center":
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if space_after is not None:
            paragraph.paragraph_format.space_after = Pt(space_after)
        return paragraph

    def bullets(self, items, style="List Bullet"):
        for item in items:
            paragraph = self.doc.add_paragraph(style=style)
            paragraph.paragraph_format.space_after = Pt(1)
            for number, part in enumerate(item.split("**")):
                paragraph.add_run(part).bold = number % 2 == 1

    def table(self, headers, rows, caption=None, widths=None, size=9.5, bold_row=None):
        if caption:
            self.tables += 1
            paragraph = self.text(f"Table {self.tables}. {caption}", italic=True, size=9, colour=GREY, space_after=2)
            paragraph.paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=1, cols=len(headers))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for column, header in enumerate(headers):
            cell = table.rows[0].cells[column]
            cell.text = str(header)
            shade(cell, "DCE6F2")
        for row in rows:
            cells = table.add_row().cells
            for column, value in enumerate(row):
                cells[column].text = str(value)
        for row_number, row in enumerate(table.rows):
            # never split a row over two pages, and keep small tables together
            properties = row._tr.get_or_add_trPr()
            properties.append(OxmlElement("w:cantSplit"))
            for column, cell in enumerate(row.cells):
                if widths:
                    cell.width = Cm(widths[column])
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(0)
                    paragraph.paragraph_format.keep_with_next = row_number < len(table.rows) - 1 and len(table.rows) <= 12
                    for run in paragraph.runs:
                        run.font.size = Pt(size)
                        run.bold = row_number == 0 or (bold_row is not None and row_number - 1 == bold_row)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)
        return table

    def figure(self, path, caption, width_cm=None):
        if not path.exists():
            raise FileNotFoundError(path)
        self.figures += 1
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.add_run().add_picture(str(path), width=Cm(width_cm or self.width_cm))
        self.text(f"Figure {self.figures}. {caption}", italic=True, size=9, colour=GREY, align="center")

    def code(self, source, size=8):
        table = self.doc.add_table(rows=1, cols=1)
        table.style = "Table Grid"
        cell = table.rows[0].cells[0]
        shade(cell, "F4F4F4")
        cell.text = source.rstrip()
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
        for run in paragraph.runs:
            run.font.name = "Consolas"
            run.font.size = Pt(size)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)

    def contents(self):
        paragraph = self.doc.add_paragraph()
        add_field(paragraph, 'TOC \\o "1-1" \\h \\z', "contents")

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path):
        self.doc.save(str(path))
