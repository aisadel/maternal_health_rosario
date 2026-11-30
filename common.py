"""Small helpers shared by the three dashboards."""
import io
import pandas as pd


def make_pdf(title: str, lines: list) -> bytes:
    """Very simple one-document PDF summary (needs fpdf2)."""
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 8, title.encode("latin-1", "replace").decode("latin-1"))
    pdf.ln(2)
    pdf.set_font("Helvetica", size=11)
    for ln in lines:
        pdf.multi_cell(0, 6, str(ln).encode("latin-1", "replace").decode("latin-1"))
    return bytes(pdf.output())


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def suppress_small(df: pd.DataFrame, count_col: str, minimum: int = 5) -> pd.DataFrame:
    """Small-group suppression for exports: counts below `minimum` are replaced by '<5'."""
    out = df.copy()
    out[count_col] = out[count_col].apply(lambda v: f"<{minimum}" if v < minimum else v)
    return out
