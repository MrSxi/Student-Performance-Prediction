"""A very small PDF writer (no dependencies) for one-page-at-a-time reports.

It draws text in the standard Helvetica fonts (every PDF reader has them, so nothing is embedded), rectangles with
rounded corners, lines, polylines and circles. Coordinates are in points from the TOP-left corner of an A4 page;
they are flipped to PDF's bottom-left origin when written. Text is encoded as WinAnsi (cp1252); characters outside
it are replaced with close ASCII equivalents. Text width uses the standard Helvetica metrics, so wrapping matches
what readers render.
"""

from __future__ import annotations

import zlib
from datetime import UTC, datetime

A4 = (595.28, 841.89)

# Standard Adobe metrics (units per 1000 em) for characters 32..126.
_HELV = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556,
         556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
         667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556,
         556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584]
_HELV_BOLD = [278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556,
              556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722,
              778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333,
              611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584]
# a few WinAnsi characters above 126: bullet, en dash, em dash, quotes, ellipsis, middle dot, multiply sign
_EXTRA = {0x95: (350, 350), 0x96: (556, 556), 0x97: (1000, 1000), 0x91: (222, 278), 0x92: (222, 278), 0x93: (333, 500),
          0x94: (333, 500), 0x85: (1000, 1000), 0xB7: (278, 278), 0xD7: (584, 584), 0xA0: (278, 278)}
FONTS = {"regular": ("F1", "Helvetica"), "bold": ("F2", "Helvetica-Bold"), "italic": ("F3", "Helvetica-Oblique")}
_ASCII = {"→": "->", "←": "<-", "↑": "up", "↓": "down", "≥": ">=", "≤": "<=", "−": "-",
          " ": " ", " ": " ", "‑": "-", "‐": "-"}


def encode(s: str) -> bytes:
    for k, v in _ASCII.items():
        s = s.replace(k, v)
    return s.encode("cp1252", errors="replace")


def text_width(s: str, size: float, font: str = "regular") -> float:
    table = _HELV_BOLD if font == "bold" else _HELV
    total = 0
    for b in encode(s):
        if 32 <= b <= 126:
            total += table[b - 32]
        elif b in _EXTRA:
            total += _EXTRA[b][1 if font == "bold" else 0]
        else:
            total += 556
    return total * size / 1000.0


def wrap(s: str, size: float, font: str, max_width: float) -> list[str]:
    """Greedy word wrap. A word longer than the line is broken by characters."""
    lines: list[str] = []
    for para in s.split("\n"):
        cur = ""
        for word in para.split(" "):
            cand = word if not cur else f"{cur} {word}"
            if text_width(cand, size, font) <= max_width:
                cur = cand
                continue
            if cur:
                lines.append(cur)
            cur = ""
            while text_width(word, size, font) > max_width and len(word) > 1:
                cut = len(word)
                while cut > 1 and text_width(word[:cut], size, font) > max_width:
                    cut -= 1
                lines.append(word[:cut])
                word = word[cut:]
            cur = word
        lines.append(cur)
    return lines


def _rgb(color: str | tuple[float, float, float]) -> tuple[float, float, float]:
    if isinstance(color, tuple):
        return color
    c = color.lstrip("#")
    return int(c[0:2], 16) / 255, int(c[2:4], 16) / 255, int(c[4:6], 16) / 255


def _f(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".") if abs(x - round(x)) > 1e-9 else str(int(round(x)))


def _pdf_string(s: str) -> bytes:
    out = bytearray(b"(")
    for b in encode(s):
        if b in (0x28, 0x29, 0x5C):
            out += b"\\" + bytes([b])
        elif b < 32 or b > 126:
            out += f"\\{b:03o}".encode()
        else:
            out.append(b)
    out += b")"
    return bytes(out)


class Canvas:
    def __init__(self, size: tuple[float, float] = A4, title: str = "", producer: str = "studentpred"):
        self.width, self.height = size
        self.title, self.producer = title, producer
        self.pages: list[list[bytes]] = []
        self.page = -1

    # pages ------------------------------------------------------------------------------------------------
    def new_page(self) -> None:
        self.pages.append([])
        self.page = len(self.pages) - 1

    def use_page(self, i: int) -> None:
        self.page = i

    def _op(self, s: str | bytes) -> None:
        self.pages[self.page].append(s.encode("latin-1") if isinstance(s, str) else s)

    def _y(self, y: float) -> float:
        return self.height - y

    # drawing ----------------------------------------------------------------------------------------------
    def text(self, x: float, y: float, s: str, size: float = 10, font: str = "regular", color: str = "#000000", align: str = "left") -> float:
        """Draw one line with its BASELINE at y. Returns the text width."""
        w = text_width(s, size, font)
        if align == "right":
            x -= w
        elif align == "center":
            x -= w / 2
        r, g, b = _rgb(color)
        self._op(f"BT /{FONTS[font][0]} {_f(size)} Tf {_f(r)} {_f(g)} {_f(b)} rg 1 0 0 1 {_f(x)} {_f(self._y(y))} Tm ")
        self._op(_pdf_string(s) + b" Tj ET\n")
        return w

    def _style(self, fill: str | None, stroke: str | None, width: float, dash: tuple[float, float] | None) -> str:
        ops = []
        if fill:
            ops.append("{} {} {} rg".format(*map(_f, _rgb(fill))))
        if stroke:
            ops.append("{} {} {} RG {} w".format(*map(_f, _rgb(stroke)), _f(width)))
            ops.append(f"[{_f(dash[0])} {_f(dash[1])}] 0 d" if dash else "[] 0 d")
        return " ".join(ops)

    @staticmethod
    def _paint(fill: str | None, stroke: str | None) -> str:
        return "B" if fill and stroke else "f" if fill else "S"

    def rect(self, x: float, y: float, w: float, h: float, fill: str | None = None, stroke: str | None = None, width: float = 0.8,
             radius: float = 0) -> None:
        if not fill and not stroke:
            return
        style = self._style(fill, stroke, width, None)
        if radius <= 0:
            self._op(f"q {style} {_f(x)} {_f(self._y(y + h))} {_f(w)} {_f(h)} re {self._paint(fill, stroke)} Q\n")
            return
        r = min(radius, w / 2, h / 2)
        k = 0.5523 * r
        x0, x1, y0, y1 = x, x + w, self._y(y + h), self._y(y)  # PDF coordinates: y0 bottom, y1 top
        p = [f"{_f(x0 + r)} {_f(y0)} m", f"{_f(x1 - r)} {_f(y0)} l",
             f"{_f(x1 - r + k)} {_f(y0)} {_f(x1)} {_f(y0 + r - k)} {_f(x1)} {_f(y0 + r)} c", f"{_f(x1)} {_f(y1 - r)} l",
             f"{_f(x1)} {_f(y1 - r + k)} {_f(x1 - r + k)} {_f(y1)} {_f(x1 - r)} {_f(y1)} c", f"{_f(x0 + r)} {_f(y1)} l",
             f"{_f(x0 + r - k)} {_f(y1)} {_f(x0)} {_f(y1 - r + k)} {_f(x0)} {_f(y1 - r)} c", f"{_f(x0)} {_f(y0 + r)} l",
             f"{_f(x0)} {_f(y0 + r - k)} {_f(x0 + r - k)} {_f(y0)} {_f(x0 + r)} {_f(y0)} c", "h"]
        self._op(f"q {style} {' '.join(p)} {self._paint(fill, stroke)} Q\n")

    def line(self, x1: float, y1: float, x2: float, y2: float, color: str = "#000000", width: float = 0.8,
             dash: tuple[float, float] | None = None) -> None:
        self._op(f"q {self._style(None, color, width, dash)} 1 J {_f(x1)} {_f(self._y(y1))} m {_f(x2)} {_f(self._y(y2))} l S Q\n")

    def polyline(self, pts: list[tuple[float, float]], color: str = "#000000", width: float = 1.0) -> None:
        if len(pts) < 2:
            return
        path = " ".join(f"{_f(x)} {_f(self._y(y))} {'m' if i == 0 else 'l'}" for i, (x, y) in enumerate(pts))
        self._op(f"q {self._style(None, color, width, None)} 1 J 1 j {path} S Q\n")

    def circle(self, cx: float, cy: float, r: float, fill: str | None = None, stroke: str | None = None, width: float = 0.8) -> None:
        k = 0.5523 * r
        x, y = cx, self._y(cy)
        p = [f"{_f(x + r)} {_f(y)} m", f"{_f(x + r)} {_f(y + k)} {_f(x + k)} {_f(y + r)} {_f(x)} {_f(y + r)} c",
             f"{_f(x - k)} {_f(y + r)} {_f(x - r)} {_f(y + k)} {_f(x - r)} {_f(y)} c",
             f"{_f(x - r)} {_f(y - k)} {_f(x - k)} {_f(y - r)} {_f(x)} {_f(y - r)} c",
             f"{_f(x + k)} {_f(y - r)} {_f(x + r)} {_f(y - k)} {_f(x + r)} {_f(y)} c", "h"]
        self._op(f"q {self._style(fill, stroke, width, None)} {' '.join(p)} {self._paint(fill, stroke)} Q\n")

    # output -----------------------------------------------------------------------------------------------
    def to_bytes(self, created: datetime | None = None) -> bytes:
        created = created or datetime.now(UTC)
        objs: list[bytes] = []  # object n is objs[n - 1]

        def add(body: bytes) -> int:
            objs.append(body)
            return len(objs)

        catalog = add(b"")  # filled in below
        pages_id = add(b"")
        font_ids = {key: add(f"<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>".encode())
                    for key, (_, base) in FONTS.items()}
        fonts = " ".join(f"/{FONTS[k][0]} {i} 0 R" for k, i in font_ids.items())
        kids = []
        for ops in self.pages:
            raw = b"".join(ops)
            data = zlib.compress(raw, 9)
            content = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream")
            kids.append(add(f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {_f(self.width)} {_f(self.height)}] "
                            f"/Resources << /Font << {fonts} >> >> /Contents {content} 0 R >>".encode()))
        objs[pages_id - 1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
        objs[catalog - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode()
        stamp = created.strftime("D:%Y%m%d%H%M%SZ")
        info = add(b"<< /Title " + _pdf_string(self.title) + b" /Producer " + _pdf_string(self.producer)
                   + b" /CreationDate " + _pdf_string(stamp) + b" >>")
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, body in enumerate(objs, start=1):
            offsets.append(len(out))
            out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
        out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
        out += f"trailer\n<< /Size {len(objs) + 1} /Root {catalog} 0 R /Info {info} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
        return bytes(out)
