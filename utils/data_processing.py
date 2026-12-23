"""
Data Processing Utilities
==========================
Loads, validates, cleans, summarizes, and exports the BTech Student Performance
Excel dataset (`data/BTech_Student_Performance_Dataset.xlsx`).

Supports reading and exporting `.xlsx` files via `openpyxl` (with a built-in
pure-stdlib XML reader fallback so loading works even without `openpyxl`).
Streamlit caching is initialized lazily only inside an active Streamlit runtime
so CLI scripts like `train_models.py` run cleanly with zero warnings.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import pandas as pd

from utils.theme import (
    CATEGORY_ORDER,
    FEATURE_COLS,
    FORMULA_WEIGHTS,
    STUDY_HOURS_SCALE,
    TIER_HIGH_THRESHOLD,
    TIER_LOW_THRESHOLD,
)


# ------------------------------------------------------------------
# Paths & schema definitions
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_PATH = os.path.join(BASE_DIR, "data", "BTech_Student_Performance_Dataset.xlsx")
DATA_SHEET_NAME = "Student Dataset"
NOTES_SHEET_NAME = "Dataset Notes"

COLUMN_RENAME_MAP = {
    "Student ID": "student_id",
    "Student Name": "student_name",
    "Attendance (%)": "attendance",
    "Internal Marks": "internal_marks",
    "Assignment Marks": "assignment_marks",
    "Previous Marks": "previous_marks",
    "Study Hours": "study_hours",
    "Performance Score": "performance_score",
    "Performance": "performance_category",
}

DISPLAY_COLUMN_MAP = {
    "student_id": "Student ID",
    "student_name": "Student Name",
    "attendance": "Attendance (%)",
    "internal_marks": "Internal Marks",
    "assignment_marks": "Assignment Marks",
    "previous_marks": "Previous Marks",
    "study_hours": "Study Hours",
    "performance_score": "Performance Score",
    "performance_category": "Performance",
}

EXPECTED_COLUMNS = [
    "student_id",
    "student_name",
    "attendance",
    "internal_marks",
    "assignment_marks",
    "previous_marks",
    "study_hours",
    "performance_score",
    "performance_category",
]

NUMERIC_COLUMNS = FEATURE_COLS + ["performance_score"]

UPLOAD_COLUMN_ALIASES = {
    "student_id": ["student_id", "student id", "id", "roll no", "roll number", "roll_no"],
    "student_name": ["student_name", "student name", "name", "full name", "full_name"],
    "attendance": ["attendance", "attendance (%)", "attendance%", "attendance_pct", "att"],
    "internal_marks": ["internal_marks", "internal marks", "internal", "internals"],
    "assignment_marks": ["assignment_marks", "assignment marks", "assignment", "assignments"],
    "previous_marks": ["previous_marks", "previous marks", "previous exam", "previous exam marks", "prev_marks"],
    "study_hours": ["study_hours", "study hours", "study hours/day", "study hours per day", "daily study hours"],
}

# Greek homoglyphs observed in two supplied names (STU011, STU049)
_HOMOGLYPH_TRANS = str.maketrans({
    "\u0391": "A",
    "\u0392": "B",
    "\u0395": "E",
    "\u0396": "Z",
    "\u0397": "H",
    "\u0399": "I",
    "\u039a": "K",
    "\u039c": "M",
    "\u039d": "N",
    "\u039f": "O",
    "\u03a1": "P",
    "\u03a4": "T",
    "\u03a5": "Y",
    "\u03a7": "X",
})

_cached_loaders: Dict[str, object] = {}


def _has_streamlit_runtime() -> bool:
    """Return True only when running inside an active Streamlit server session."""
    try:
        import streamlit as st
        return bool(st.runtime.exists())
    except Exception:
        return False


def _report_error(msg: str) -> None:
    """Show a Streamlit error banner when inside a session."""
    if _has_streamlit_runtime():
        import streamlit as st
        st.error(msg)


# ------------------------------------------------------------------
# Low-level XLSX reader fallback (no external dependency required)
# ------------------------------------------------------------------
def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def _read_xlsx_stdlib(source, sheet_name: Optional[str] = None) -> List[List[Optional[str]]]:
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    ns_pkg_rel = "http://schemas.openxmlformats.org/package/2006/relationships"

    if hasattr(source, "read"):
        raw = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        zf_ctx = zipfile.ZipFile(io.BytesIO(raw))
    elif isinstance(source, (bytes, bytearray)):
        zf_ctx = zipfile.ZipFile(io.BytesIO(source))
    else:
        zf_ctx = zipfile.ZipFile(source)

    with zf_ctx as zf:
        names = set(zf.namelist())
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{{{ns_main}}}si"):
                shared_strings.append(
                    "".join(t.text or "" for t in si.iter(f"{{{ns_main}}}t"))
                )

        rel_map: Dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root.findall(f"{{{ns_pkg_rel}}}Relationship"):
                target = rel.attrib.get("Target", "").lstrip("/")
                if target and not target.startswith("xl/"):
                    target = f"xl/{target}"
                rel_map[rel.attrib.get("Id", "")] = target

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets = wb_root.findall(f".//{{{ns_main}}}sheet")
        target_xml = None
        for idx, sh in enumerate(sheets):
            name = sh.attrib.get("name", "")
            rid = sh.attrib.get(f"{{{ns_rel}}}id", "")
            xml_path = rel_map.get(rid, f"xl/worksheets/sheet{idx + 1}.xml")
            if sheet_name is None and idx == 0:
                target_xml = xml_path
                break
            if sheet_name is not None and name.strip().lower() == sheet_name.strip().lower():
                target_xml = xml_path
                break
        if target_xml is None and sheets:
            first_rid = sheets[0].attrib.get(f"{{{ns_rel}}}id", "")
            target_xml = rel_map.get(first_rid, "xl/worksheets/sheet1.xml")

        if not target_xml or target_xml not in names:
            raise ValueError(f"Worksheet '{sheet_name}' not found in workbook.")

        sheet_root = ET.fromstring(zf.read(target_xml))
        parsed_rows: List[Dict[int, Optional[str]]] = []
        max_col_idx = -1

        for row_el in sheet_root.findall(f".//{{{ns_main}}}sheetData/{{{ns_main}}}row"):
            row_map: Dict[int, Optional[str]] = {}
            next_col = 0
            for cell_el in row_el.findall(f"{{{ns_main}}}c"):
                ref = cell_el.attrib.get("r", "")
                m = re.match(r"([A-Za-z]+)", ref)
                col_idx = _col_letters_to_index(m.group(1)) if m else next_col
                next_col = col_idx + 1
                max_col_idx = max(max_col_idx, col_idx)

                cell_type = cell_el.attrib.get("t")
                v_el = cell_el.find(f"{{{ns_main}}}v")
                is_el = cell_el.find(f"{{{ns_main}}}is")

                if cell_type == "s" and v_el is not None and v_el.text is not None:
                    val: Optional[str] = shared_strings[int(v_el.text)]
                elif cell_type == "inlineStr" and is_el is not None:
                    val = "".join(t.text or "" for t in is_el.iter(f"{{{ns_main}}}t"))
                elif cell_type == "b" and v_el is not None:
                    val = "True" if v_el.text == "1" else "False"
                elif v_el is not None:
                    val = v_el.text
                else:
                    val = None

                row_map[col_idx] = val
            parsed_rows.append(row_map)

        if max_col_idx < 0:
            return []
        return [[r.get(i) for i in range(max_col_idx + 1)] for r in parsed_rows]


def read_excel_sheet(source, sheet_name: Optional[str] = None, header: bool = True) -> pd.DataFrame:
    """Read an Excel worksheet using openpyxl if installed, otherwise stdlib XML fallback."""
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_excel(
            source,
            sheet_name=sheet_name if sheet_name is not None else 0,
            header=0 if header else None,
            engine="openpyxl",
        )
    except ImportError:
        rows = _read_xlsx_stdlib(source, sheet_name=sheet_name)
        if not rows:
            return pd.DataFrame()
        if header:
            raw_cols = rows[0]
            cols = [
                str(c).strip() if c is not None else f"Column_{i}"
                for i, c in enumerate(raw_cols)
            ]
            return pd.DataFrame(rows[1:], columns=cols)
        return pd.DataFrame(rows)


def to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Sheet1") -> Optional[bytes]:
    """
    Export a DataFrame as a formatted `.xlsx` workbook matching the source
    workbook's navy header styling (`#1F4E78`), frozen header row, autofilter,
    and auto-fitted column widths. Returns None if `openpyxl` is unavailable.
    """
    try:
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        return None

    buffer = io.BytesIO()
    safe_sheet = re.sub(r"[\[\]:*?/\\]", "_", sheet_name)[:31] or "Sheet1"
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=safe_sheet)
        ws = writer.sheets[safe_sheet]

        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=11)
        header_align = Alignment(horizontal="center", vertical="center")

        for col_idx, col_name in enumerate(df.columns, start=1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_align

            # Estimate column width cleanly from header and values
            max_len = len(str(col_name))
            if not df.empty:
                sample_max = int(df[col_name].astype(str).str.len().max())
                max_len = max(max_len, sample_max)
            ws.column_dimensions[get_column_letter(col_idx)].width = min(40, max(12, max_len + 4))

        ws.freeze_panes = "A2"
        if len(df.columns) > 0:
            last_col = get_column_letter(len(df.columns))
            ws.auto_filter.ref = f"A1:{last_col}{len(df) + 1}"

    return buffer.getvalue()


# ------------------------------------------------------------------
# Core dataset helpers
# ------------------------------------------------------------------
def get_dataset_fingerprint(filepath: str = DEFAULT_DATA_PATH) -> str:
    """Return SHA-256 fingerprint of the dataset file for cache/model sync."""
    if not os.path.exists(filepath):
        return ""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_student_name(name: str) -> Tuple[str, bool]:
    """Normalize visually identical Greek homoglyphs to Latin ASCII."""
    s = str(name).strip()
    cleaned = s.translate(_HOMOGLYPH_TRANS)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned, (cleaned != s)


def compute_formula_score(
    attendance: float,
    internal_marks: float,
    assignment_marks: float,
    previous_marks: float,
    study_hours: float,
) -> float:
    """Compute composite score using the workbook's 'Dataset Notes' formula."""
    study_scaled = max(0.0, min(100.0, (float(study_hours) / STUDY_HOURS_SCALE) * 100.0))
    score = (
        FORMULA_WEIGHTS["attendance"] * float(attendance)
        + FORMULA_WEIGHTS["internal_marks"] * float(internal_marks)
        + FORMULA_WEIGHTS["assignment_marks"] * float(assignment_marks)
        + FORMULA_WEIGHTS["previous_marks"] * float(previous_marks)
        + FORMULA_WEIGHTS["study_hours"] * study_scaled
    )
    return round(float(score), 1)


def score_to_category(score: float) -> str:
    """Map a 0–100 score to Low / Medium / High."""
    if score >= TIER_HIGH_THRESHOLD:
        return "High"
    if score >= TIER_LOW_THRESHOLD:
        return "Medium"
    return "Low"


def _load_data_uncached(filepath: str) -> Tuple[Optional[pd.DataFrame], Dict[str, int]]:
    cleaning_stats = {
        "raw_rows": 0,
        "dropped_rows": 0,
        "homoglyphs_normalized": 0,
        "missing_values_raw": 0,
        "duplicate_ids": 0,
        "duplicate_names": 0,
    }
    try:
        raw_df = read_excel_sheet(filepath, sheet_name=DATA_SHEET_NAME, header=True)
    except FileNotFoundError:
        _report_error(f"Data file not found: {filepath}")
        return None, cleaning_stats
    except Exception as exc:
        _report_error(f"Error loading dataset: {exc}")
        return None, cleaning_stats

    if raw_df is None or raw_df.empty:
        return None, cleaning_stats

    df = raw_df.rename(columns={c: COLUMN_RENAME_MAP.get(str(c).strip(), str(c).strip()) for c in raw_df.columns})
    cleaning_stats["raw_rows"] = int(len(df))

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        _report_error(f"Dataset is missing required columns: {', '.join(missing_cols)}")
        return None, cleaning_stats

    df = df[EXPECTED_COLUMNS].copy()
    cleaning_stats["missing_values_raw"] = int(df.isna().sum().sum())

    df["student_id"] = df["student_id"].astype(str).str.strip()
    df["performance_category"] = df["performance_category"].astype(str).str.strip().str.title()

    cleaned_names = []
    norm_count = 0
    for val in df["student_name"]:
        cleaned, changed = normalize_student_name(val)
        cleaned_names.append(cleaned)
        if changed:
            norm_count += 1
    df["student_name"] = cleaned_names
    cleaning_stats["homoglyphs_normalized"] = norm_count

    cleaning_stats["duplicate_ids"] = int(df["student_id"].duplicated().sum())
    cleaning_stats["duplicate_names"] = int(df["student_name"].duplicated().sum())

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").round(1)

    df = df.dropna(subset=NUMERIC_COLUMNS + ["student_id", "performance_category"])
    df = df[df["performance_category"].isin(CATEGORY_ORDER)].reset_index(drop=True)
    cleaning_stats["dropped_rows"] = cleaning_stats["raw_rows"] - int(len(df))

    if df.empty:
        return None, cleaning_stats

    return df, cleaning_stats


def _load_dataset_notes_uncached(filepath: str) -> List[Tuple[str, str]]:
    try:
        notes_df = read_excel_sheet(filepath, sheet_name=NOTES_SHEET_NAME, header=False)
    except Exception:
        return []
    notes: List[Tuple[str, str]] = []
    if notes_df is None or notes_df.empty:
        return notes
    for _, row in notes_df.iterrows():
        k = str(row.iloc[0]).strip() if len(row) > 0 and pd.notna(row.iloc[0]) else ""
        v = str(row.iloc[1]).strip() if len(row) > 1 and pd.notna(row.iloc[1]) else ""
        if k and v and k.lower() != "none" and v.lower() != "none":
            notes.append((k, v))
    return notes


def _get_cached_data_loader():
    if "data" not in _cached_loaders:
        import streamlit as st
        _cached_loaders["data"] = st.cache_data(show_spinner=False)(_load_data_uncached)
    return _cached_loaders["data"]


def _get_cached_notes_loader():
    if "notes" not in _cached_loaders:
        import streamlit as st
        _cached_loaders["notes"] = st.cache_data(show_spinner=False)(_load_dataset_notes_uncached)
    return _cached_loaders["notes"]


def load_data(filepath: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Load the BTech student dataset, caching only inside active Streamlit sessions."""
    path = filepath or DEFAULT_DATA_PATH
    if _has_streamlit_runtime():
        fp = get_dataset_fingerprint(path)
        df, _ = _load_data_by_fp(path, fp)
        return df.copy() if df is not None else None
    df, _ = _load_data_uncached(path)
    return df


def _load_data_by_fp(filepath: str, fingerprint: str):
    if "data_fp" not in _cached_loaders:
        import streamlit as st

        @st.cache_data(show_spinner=False)
        def _inner(p: str, _fp: str):
            return _load_data_uncached(p)

        _cached_loaders["data_fp"] = _inner
    return _cached_loaders["data_fp"](filepath, fingerprint)


def load_cleaning_stats(filepath: Optional[str] = None) -> Dict[str, int]:
    path = filepath or DEFAULT_DATA_PATH
    if _has_streamlit_runtime():
        fp = get_dataset_fingerprint(path)
        _, stats = _load_data_by_fp(path, fp)
        return dict(stats)
    _, stats = _load_data_uncached(path)
    return stats


def load_dataset_notes(filepath: Optional[str] = None) -> List[Tuple[str, str]]:
    path = filepath or DEFAULT_DATA_PATH
    if _has_streamlit_runtime():
        fp = get_dataset_fingerprint(path)
        if "notes_fp" not in _cached_loaders:
            import streamlit as st

            @st.cache_data(show_spinner=False)
            def _inner(p: str, _fp: str):
                return _load_dataset_notes_uncached(p)

            _cached_loaders["notes_fp"] = _inner
        return list(_cached_loaders["notes_fp"](path, fp))
    return _load_dataset_notes_uncached(path)


def apply_anonymization(df: pd.DataFrame, anonymize: bool = False) -> pd.DataFrame:
    """Optionally replace supplied student names with anonymized labels."""
    if df is None or df.empty or not anonymize or "student_name" not in df.columns:
        return df
    out = df.copy()
    if "student_id" in out.columns:
        out["student_name"] = out["student_id"].apply(lambda sid: f"Student ({sid})")
    else:
        out["student_name"] = [f"Student {i + 1:03d}" for i in range(len(out))]
    return out


# ------------------------------------------------------------------
# Analytics & Data Quality Helpers
# ------------------------------------------------------------------
def get_summary_stats(df: Optional[pd.DataFrame]) -> Dict[str, float]:
    if df is None or df.empty:
        return {
            "total_students": 0,
            "avg_attendance": 0.0,
            "avg_internal_marks": 0.0,
            "avg_assignment_marks": 0.0,
            "avg_previous_marks": 0.0,
            "avg_study_hours": 0.0,
            "avg_performance_score": 0.0,
            "high_performers": 0,
            "medium_performers": 0,
            "low_performers": 0,
        }
    counts = df["performance_category"].value_counts()
    return {
        "total_students": int(len(df)),
        "avg_attendance": round(float(df["attendance"].mean()), 1),
        "avg_internal_marks": round(float(df["internal_marks"].mean()), 1),
        "avg_assignment_marks": round(float(df["assignment_marks"].mean()), 1),
        "avg_previous_marks": round(float(df["previous_marks"].mean()), 1),
        "avg_study_hours": round(float(df["study_hours"].mean()), 1),
        "avg_performance_score": round(float(df["performance_score"].mean()), 1),
        "high_performers": int(counts.get("High", 0)),
        "medium_performers": int(counts.get("Medium", 0)),
        "low_performers": int(counts.get("Low", 0)),
    }


def get_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[NUMERIC_COLUMNS].corr().round(3)


def get_data_quality_report(df: pd.DataFrame, filepath: Optional[str] = None) -> Dict:
    cleaning = load_cleaning_stats(filepath)
    expected_cats = df["performance_score"].apply(score_to_category)
    threshold_mismatches = int((expected_cats != df["performance_category"]).sum())

    formula_scores = df.apply(
        lambda r: compute_formula_score(
            r["attendance"],
            r["internal_marks"],
            r["assignment_marks"],
            r["previous_marks"],
            r["study_hours"],
        ),
        axis=1,
    )
    formula_abs_err = (formula_scores - df["performance_score"]).abs()

    low_max = float(df.loc[df["performance_category"] == "Low", "performance_score"].max()) if (df["performance_category"] == "Low").any() else None
    med_min = float(df.loc[df["performance_category"] == "Medium", "performance_score"].min()) if (df["performance_category"] == "Medium").any() else None
    med_max = float(df.loc[df["performance_category"] == "Medium", "performance_score"].max()) if (df["performance_category"] == "Medium").any() else None
    high_min = float(df.loc[df["performance_category"] == "High", "performance_score"].min()) if (df["performance_category"] == "High").any() else None

    return {
        **cleaning,
        "valid_rows": int(len(df)),
        "column_count": int(len(df.columns)),
        "nulls_remaining": int(df.isna().sum().sum()),
        "threshold_mismatches": threshold_mismatches,
        "formula_mae": round(float(formula_abs_err.mean()), 4),
        "formula_max_err": round(float(formula_abs_err.max()), 4),
        "tier_bounds": {
            "low_max": low_max,
            "medium_min": med_min,
            "medium_max": med_max,
            "high_min": high_min,
        },
        "ranges": {
            col: {
                "min": round(float(df[col].min()), 1),
                "max": round(float(df[col].max()), 1),
                "mean": round(float(df[col].mean()), 2),
                "std": round(float(df[col].std()), 2),
                "median": round(float(df[col].median()), 1),
            }
            for col in NUMERIC_COLUMNS
        },
    }


def get_iqr_outliers(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NUMERIC_COLUMNS:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        rows.append({
            "Feature": DISPLAY_COLUMN_MAP.get(col, col),
            "Q1": round(q1, 1),
            "Q3": round(q3, 1),
            "IQR": round(iqr, 1),
            "Lower Fence": round(lower, 1),
            "Upper Fence": round(upper, 1),
            "Outlier Count": int(mask.sum()),
        })
    return pd.DataFrame(rows)


def get_cohort_percentiles(df: pd.DataFrame, values: Dict[str, float]) -> Dict[str, float]:
    percentiles = {}
    for col, val in values.items():
        if col in df.columns and len(df) > 0:
            percentiles[col] = round(float((df[col] <= float(val)).mean() * 100.0), 1)
    return percentiles


# ------------------------------------------------------------------
# Uploaded batch file parsing (CSV / XLSX)
# ------------------------------------------------------------------
def parse_uploaded_batch_file(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    try:
        filename = getattr(uploaded_file, "name", "").lower()
        if filename.endswith(".xlsx") or filename.endswith(".xls"):
            raw_df = read_excel_sheet(uploaded_file, sheet_name=None, header=True)
        elif filename.endswith(".csv"):
            uploaded_file.seek(0)
            raw_df = pd.read_csv(uploaded_file)
        else:
            return None, "Unsupported file format. Please upload a .csv or .xlsx file."
    except Exception as exc:
        return None, f"Could not read uploaded file: {exc}"

    if raw_df is None or raw_df.empty:
        return None, "The uploaded file is empty."

    lower_lookup = {str(c).strip().lower(): c for c in raw_df.columns}
    mapped_cols: Dict[str, str] = {}
    for canonical, aliases in UPLOAD_COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower_lookup:
                mapped_cols[canonical] = lower_lookup[alias]
                break

    missing_features = [f for f in FEATURE_COLS if f not in mapped_cols]
    if missing_features:
        expected_human = ", ".join(DISPLAY_COLUMN_MAP[f] for f in missing_features)
        return None, f"Uploaded file is missing required feature columns: {expected_human}"

    out = pd.DataFrame()
    if "student_id" in mapped_cols:
        out["student_id"] = raw_df[mapped_cols["student_id"]].astype(str).str.strip()
    else:
        out["student_id"] = [f"ROW{i + 1:03d}" for i in range(len(raw_df))]

    if "student_name" in mapped_cols:
        out["student_name"] = raw_df[mapped_cols["student_name"]].apply(lambda v: normalize_student_name(v)[0])
    else:
        out["student_name"] = "—"

    for col in FEATURE_COLS:
        out[col] = pd.to_numeric(raw_df[mapped_cols[col]], errors="coerce")

    if "performance" in lower_lookup:
        out["actual_category"] = raw_df[lower_lookup["performance"]].astype(str).str.strip().str.title()
    elif "performance_category" in lower_lookup:
        out["actual_category"] = raw_df[lower_lookup["performance_category"]].astype(str).str.strip().str.title()

    before = len(out)
    out = out.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    if out.empty:
        return None, "No valid numeric rows found after cleaning feature columns."

    for col in ["attendance", "internal_marks", "assignment_marks", "previous_marks"]:
        out[col] = out[col].clip(0.0, 100.0).round(1)
    out["study_hours"] = out["study_hours"].clip(0.0, 12.0).round(1)

    dropped = before - len(out)
    msg = f"Dropped {dropped} incomplete row(s) during validation." if dropped > 0 else None
    return out, msg
