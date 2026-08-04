"""
Pandas Playground — Universal Pandas Data Editor
A Streamlit app that lets you upload any tabular file, apply pandas
operations through a point-and-click UI, track every change (with the
equivalent pandas code logged automatically), visualize the data, and
export the result — while always keeping the original file safe.

Run with:  streamlit run app.py
"""

import io
import csv
import json
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

try:
    import chardet
    HAS_CHARDET = True
except ImportError:
    HAS_CHARDET = False


# --------------------------------------------------------------------------
# Page config + theme
# --------------------------------------------------------------------------
st.set_page_config(page_title="Pandas Playground", page_icon="🐼", layout="wide")

FALLBACK_ENCODINGS = ["utf-8", "utf-8-sig", "latin1", "cp1252"]

NAV_PAGES = [
    ("🏠", "Data Overview"),
    ("✏️", "Add / Update / Delete"),
    ("🧹", "Data Cleaning"),
    ("🔀", "Transformations & Selection"),
    ("📊", "Statistics & GroupBy"),
    ("🛠️", "Feature Engineering"),
    ("🔤", "Date & String Operations"),
    ("📈", "Data Visualizations"),
    ("💾", "Export & Code Log"),
]


def inject_css():
    st.markdown(
        """
        <style>
        /* ---- global ---- */
        html, body, [class*="css"] { font-family: 'Segoe UI', 'Inter', sans-serif; }
        .block-container { padding-top: 1.6rem; }

        /* ---- sidebar ---- */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #161d2b 0%, #1b2333 100%);
            border-right: 1px solid #2a3244;
        }
        section[data-testid="stSidebar"] * { color: #eef1f8 !important; }
        section[data-testid="stSidebar"] hr { border-color: #2a3244; }

        section[data-testid="stSidebar"] .stButton>button {
            background-color: #232c40;
            border: 1px solid #333f58;
            color: #eef1f8;
            border-radius: 8px;
            font-weight: 500;
        }
        section[data-testid="stSidebar"] .stButton>button:hover {
            border-color: #ff4b4b;
            color: #ff8080;
        }
        section[data-testid="stSidebar"] .stDownloadButton>button {
            background-color: #232c40;
            border: 1px solid #333f58;
            border-radius: 8px;
        }

        /* ---- nav radio styled as a menu ---- */
        div[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 2px;
        }
        div[data-testid="stSidebar"] div[role="radiogroup"] label {
            font-size: 16px;
            font-weight: 600;
            padding: 10px 8px;
            border-radius: 8px;
            width: 100%;
        }
        div[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: #232c40;
        }
        div[data-testid="stSidebar"] div[role="radiogroup"] input[type="radio"] {
            accent-color: #ff4b4b;
            width: 17px;
            height: 17px;
        }

        .nav-title {
            font-size: 13px;
            letter-spacing: 1.5px;
            text-transform: uppercase;
            color: #8b95ab !important;
            font-weight: 700;
            margin: 4px 0 6px 2px;
        }

        /* ---- main content cards ---- */
        div[data-testid="stMetric"] {
            background: #f7f8fb;
            border: 1px solid #e7e9f0;
            border-radius: 12px;
            padding: 14px 10px 6px 10px;
        }
        .app-header {
            padding: 18px 22px;
            border-radius: 14px;
            background: linear-gradient(90deg, #1b2333 0%, #2b3654 100%);
            color: white;
            margin-bottom: 18px;
        }
        .app-header h1 { margin: 0; font-size: 26px; }
        .app-header p { margin: 4px 0 0 0; color: #c7cede; font-size: 14px; }

        .section-badge {
            display: inline-block;
            background: #eef1ff;
            color: #3b4a9e;
            border-radius: 999px;
            padding: 3px 12px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.4px;
            margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Low level helpers: file detection & loading
# --------------------------------------------------------------------------
def detect_encoding(raw_bytes: bytes) -> str:
    sample = raw_bytes[:200_000]
    if HAS_CHARDET:
        try:
            result = chardet.detect(sample)
            if result and result.get("encoding") and result.get("confidence", 0) > 0.5:
                return result["encoding"]
        except Exception:
            pass
    for enc in FALLBACK_ENCODINGS:
        try:
            sample.decode(enc)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return "utf-8"


def detect_delimiter(text_sample: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text_sample, delimiters=[",", ";", "\t", "|"])
        return dialect.delimiter
    except Exception:
        counts = {d: text_sample.count(d) for d in [",", ";", "\t", "|"]}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def load_delimited(raw_bytes: bytes, forced_delimiter: str = None):
    encoding = detect_encoding(raw_bytes)
    text_sample = raw_bytes[:20_000].decode(encoding, errors="replace")
    delimiter = forced_delimiter or detect_delimiter(text_sample)
    df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, sep=delimiter, engine="python")
    return df, {"encoding": encoding, "delimiter": repr(delimiter)}


def load_json(raw_bytes: bytes):
    try:
        df = pd.read_json(io.BytesIO(raw_bytes))
    except ValueError:
        df = pd.read_json(io.BytesIO(raw_bytes), lines=True)
    return df, {}


def load_parquet(raw_bytes: bytes):
    df = pd.read_parquet(io.BytesIO(raw_bytes))
    return df, {}


def convert_df_to_bytes(df: pd.DataFrame, fmt: str) -> bytes:
    if fmt == "CSV":
        return df.to_csv(index=False).encode("utf-8")
    if fmt == "Excel":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Sheet1")
        return buf.getvalue()
    if fmt == "JSON":
        return df.to_json(orient="records", indent=2).encode("utf-8")
    if fmt == "Parquet":
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        return buf.getvalue()
    raise ValueError(f"Unsupported format: {fmt}")


EXT_MIME = {
    "CSV": ("text/csv", "csv"),
    "Excel": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
    "JSON": ("application/json", "json"),
    "Parquet": ("application/octet-stream", "parquet"),
}


# --------------------------------------------------------------------------
# Session state / history management
# --------------------------------------------------------------------------
def init_session():
    defaults = {
        "loaded": False,
        "history": [],          # list of {"df", "desc", "time", "code"}
        "history_index": -1,
        "original_bytes": None,
        "original_filename": None,
        "second_file_df": None,
        "second_file_name": None,
        "nav_page": NAV_PAGES[0][1],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_current_df() -> pd.DataFrame:
    return st.session_state.history[st.session_state.history_index]["df"]


def apply_op(new_df: pd.DataFrame, desc: str, code: str = ""):
    """Push a new state onto the history stack (truncating any redo branch)."""
    st.session_state.history = st.session_state.history[: st.session_state.history_index + 1]
    st.session_state.history.append(
        {
            "df": new_df.reset_index(drop=True) if isinstance(new_df, pd.DataFrame) else new_df,
            "desc": desc,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "code": code or "# " + desc,
        }
    )
    st.session_state.history_index += 1
    st.success(f"✅ Applied: {desc}")
    st.rerun()


def start_fresh(df: pd.DataFrame, raw_bytes: bytes, filename: str, load_code: str, extra_desc: str = ""):
    st.session_state.history = [
        {
            "df": df.reset_index(drop=True),
            "desc": f"Original file loaded{extra_desc}",
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "code": load_code,
        }
    ]
    st.session_state.history_index = 0
    st.session_state.original_bytes = raw_bytes
    st.session_state.original_filename = filename
    st.session_state.loaded = True


def reset_all():
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    init_session()


# --------------------------------------------------------------------------
# Small utility: build a boolean mask for a single filter condition
# --------------------------------------------------------------------------
def cast_value(series: pd.Series, raw_value: str):
    dtype = series.dtype
    try:
        if pd.api.types.is_integer_dtype(dtype):
            return int(raw_value)
        if pd.api.types.is_float_dtype(dtype):
            return float(raw_value)
        if pd.api.types.is_bool_dtype(dtype):
            return raw_value.strip().lower() in ("true", "1", "yes")
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return pd.to_datetime(raw_value)
    except Exception:
        pass
    return raw_value


def build_condition_mask(df, col, op, raw_value):
    series = df[col]
    if op == "is null":
        return series.isna()
    if op == "is not null":
        return series.notna()
    if op == "in list":
        items = [v.strip() for v in raw_value.split(",")]
        casted = [cast_value(series, v) for v in items]
        return series.isin(casted)
    if op in ("contains", "starts with", "ends with"):
        s = series.astype(str)
        val = str(raw_value)
        if op == "contains":
            return s.str.contains(val, case=False, na=False)
        if op == "starts with":
            return s.str.startswith(val, na=False)
        return s.str.endswith(val, na=False)

    val = cast_value(series, raw_value)
    if op == "==":
        return series == val
    if op == "!=":
        return series != val
    if op == ">":
        return series > val
    if op == "<":
        return series < val
    if op == ">=":
        return series >= val
    if op == "<=":
        return series <= val
    raise ValueError(f"Unknown operator {op}")


def mask_expr_code(col, op, raw_value):
    """Produce a human-readable pandas code snippet for a filter condition."""
    if op == "is null":
        return f"df['{col}'].isna()"
    if op == "is not null":
        return f"df['{col}'].notna()"
    if op == "in list":
        items = [v.strip() for v in raw_value.split(",")]
        return f"df['{col}'].isin({items})"
    if op == "contains":
        return f"df['{col}'].astype(str).str.contains('{raw_value}', case=False, na=False)"
    if op == "starts with":
        return f"df['{col}'].astype(str).str.startswith('{raw_value}', na=False)"
    if op == "ends with":
        return f"df['{col}'].astype(str).str.endswith('{raw_value}', na=False)"
    return f"df['{col}'] {op} {raw_value!r}"


# --------------------------------------------------------------------------
# UI: Sidebar (always visible controls + navigation menu)
# --------------------------------------------------------------------------
def render_sidebar():
    st.sidebar.markdown("## 🐼 Pandas Playground")

    if not st.session_state.loaded:
        st.sidebar.info("Upload a file to unlock the toolkit.")
        return

    df_now = get_current_df()
    st.sidebar.markdown(f"**File:** `{st.session_state.original_filename}`")
    st.sidebar.caption(f"Current shape: {df_now.shape[0]} rows × {df_now.shape[1]} cols")

    with st.sidebar.expander("⚙️ Session controls", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            if st.button("↩️ Undo", disabled=st.session_state.history_index <= 0, use_container_width=True):
                st.session_state.history_index -= 1
                st.rerun()
        with c2:
            if st.button(
                "↪️ Redo",
                disabled=st.session_state.history_index >= len(st.session_state.history) - 1,
                use_container_width=True,
            ):
                st.session_state.history_index += 1
                st.rerun()

        if st.button("🔄 Reset to Original", use_container_width=True):
            apply_op(st.session_state.history[0]["df"].copy(), "Reset to original", "df = df_original.copy()")

        if st.button("🗑️ Start Over (new file)", use_container_width=True):
            reset_all()
            st.rerun()

        st.download_button(
            "⬇️ Download Original File",
            data=st.session_state.original_bytes,
            file_name=st.session_state.original_filename,
            use_container_width=True,
        )

        st.markdown("**📜 Recent history**")
        recent = st.session_state.history[-6:]
        offset = len(st.session_state.history) - len(recent)
        for i, h in enumerate(recent):
            real_i = offset + i
            marker = "👉" if real_i == st.session_state.history_index else "&nbsp;&nbsp;"
            st.markdown(f"{marker} `{h['time'][-8:]}` {h['desc']}", unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown('<div class="nav-title">Navigation Menu</div>', unsafe_allow_html=True)
    labels = [f"{icon}  {name}" for icon, name in NAV_PAGES]
    current_label = next(f"{icon}  {name}" for icon, name in NAV_PAGES if name == st.session_state.nav_page)
    choice = st.sidebar.radio(
        "Navigate", labels, index=labels.index(current_label), label_visibility="collapsed"
    )
    st.session_state.nav_page = choice.split("  ", 1)[1]


# --------------------------------------------------------------------------
# UI: Upload screen (shown before any file is loaded)
# --------------------------------------------------------------------------
def render_upload_screen():
    st.markdown(
        """
        <div class="app-header">
            <h1>🐼 Pandas Playground</h1>
            <p>Upload any tabular file, clean and transform it with point-and-click controls,
            visualize it, and export the result — your original file is always kept safe.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload a data file",
        type=["csv", "tsv", "txt", "xlsx", "xls", "json", "parquet"],
    )
    if uploaded is None:
        return

    raw_bytes = uploaded.getvalue()
    ext = uploaded.name.split(".")[-1].lower()

    if ext in ("xlsx", "xls"):
        try:
            xls = pd.ExcelFile(io.BytesIO(raw_bytes))
        except Exception as e:
            st.error(f"Could not read Excel file: {e}")
            return
        sheet = st.selectbox("Select sheet to load", xls.sheet_names)
        if st.button("Load file", type="primary"):
            df = pd.read_excel(xls, sheet_name=sheet)
            code = f"df = pd.read_excel('{uploaded.name}', sheet_name='{sheet}')"
            start_fresh(df, raw_bytes, uploaded.name, code, extra_desc=f" (sheet: {sheet})")
            st.rerun()

    elif ext in ("csv", "tsv", "txt"):
        forced = "\t" if ext == "tsv" else None
        with st.expander("Advanced parsing options (optional)"):
            override = st.checkbox("Manually set delimiter")
            manual_delim = None
            if override:
                choice = st.selectbox("Delimiter", [",", ";", "\\t", "|"])
                manual_delim = "\t" if choice == "\\t" else choice
        try:
            df, meta = load_delimited(raw_bytes, forced_delimiter=(manual_delim if override else forced))
        except Exception as e:
            st.error(f"Could not parse file: {e}")
            return
        st.caption(f"Detected encoding: `{meta.get('encoding')}` | delimiter: `{meta.get('delimiter')}`")
        st.dataframe(df.head(10), use_container_width=True)
        if st.button("Load file", type="primary"):
            code = f"df = pd.read_csv('{uploaded.name}', encoding='{meta.get('encoding')}', sep={meta.get('delimiter')})"
            start_fresh(df, raw_bytes, uploaded.name, code)
            st.rerun()

    elif ext == "json":
        try:
            df, meta = load_json(raw_bytes)
        except Exception as e:
            st.error(f"Could not parse JSON file: {e}")
            return
        st.dataframe(df.head(10), use_container_width=True)
        if st.button("Load file", type="primary"):
            code = f"df = pd.read_json('{uploaded.name}')"
            start_fresh(df, raw_bytes, uploaded.name, code)
            st.rerun()

    elif ext == "parquet":
        try:
            df, meta = load_parquet(raw_bytes)
        except Exception as e:
            st.error(f"Could not parse Parquet file: {e}")
            return
        st.dataframe(df.head(10), use_container_width=True)
        if st.button("Load file", type="primary"):
            code = f"df = pd.read_parquet('{uploaded.name}')"
            start_fresh(df, raw_bytes, uploaded.name, code)
            st.rerun()


def page_header(icon, title, subtitle):
    st.markdown(f'<span class="section-badge">{icon} {title.upper()}</span>', unsafe_allow_html=True)
    st.caption(subtitle)


# --------------------------------------------------------------------------
# PAGE: Data Overview
# --------------------------------------------------------------------------
def page_overview():
    df = get_current_df()
    page_header("🏠", "Data Overview", "Shape, dtypes, and a live preview of your current dataset.")

    search_term = st.text_input("🔎 Quick search (looks across every column, preview only)", key="ov_search")
    preview_df = df
    if search_term:
        mask = df.apply(lambda row: row.astype(str).str.contains(search_term, case=False, na=False).any(), axis=1)
        preview_df = df[mask]
        st.caption(f"Found {len(preview_df)} matching row(s) out of {len(df)}.")

    max_rows = len(preview_df)
    if max_rows <= 1:
        n = max_rows
    else:
        slider_max = min(200, max_rows)
        n = st.slider("Rows to preview", 1, slider_max, min(20, slider_max))
    st.dataframe(preview_df.head(n), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", int(df.isna().sum().sum()))
    c4.metric("Duplicate rows", int(df.duplicated().sum()))

    st.subheader("Column dtypes")
    dtype_df = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "missing": df.isna().sum().values,
        "unique": [df[c].nunique() for c in df.columns],
    })
    st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    if st.session_state.history_index > 0:
        st.subheader("🔍 Compare: before vs after last operation")
        if st.checkbox("Show comparison"):
            before = st.session_state.history[st.session_state.history_index - 1]
            after = st.session_state.history[st.session_state.history_index]
            cb, ca = st.columns(2)
            with cb:
                st.caption(f"Before — {before['desc']}")
                st.dataframe(before["df"].head(10), use_container_width=True)
                st.caption(f"Shape: {before['df'].shape}")
            with ca:
                st.caption(f"After — {after['desc']}")
                st.dataframe(after["df"].head(10), use_container_width=True)
                st.caption(f"Shape: {after['df'].shape}")


# --------------------------------------------------------------------------
# PAGE: Add / Update / Delete (row-level CRUD)
# --------------------------------------------------------------------------
def page_row_editor():
    df = get_current_df()
    page_header("✏️", "Add / Update / Delete", "Edit cells directly, add or remove rows, and find & replace values.")

    st.subheader("📝 Inline spreadsheet editor")
    st.caption(
        "Double-click a cell to update it. Use the **+** row at the bottom to add a new row, "
        "or select a row's checkbox and press the trash icon / Delete key to remove it. "
        "Nothing is applied to your history until you click **Save changes** below."
    )
    edited_df = st.data_editor(df, num_rows="dynamic", use_container_width=True, key="row_editor", height=380)

    if st.button("💾 Save changes", type="primary", key="save_editor"):
        if edited_df.equals(df):
            st.info("No changes detected.")
        else:
            row_diff = len(edited_df) - len(df)
            change_note = []
            if row_diff > 0:
                change_note.append(f"{row_diff} row(s) added")
            elif row_diff < 0:
                change_note.append(f"{-row_diff} row(s) deleted")
            if edited_df.shape == df.shape and not edited_df.equals(df):
                change_note.append("cell values updated")
            desc = "Edited data inline (" + ", ".join(change_note or ["rows/cells changed"]) + ")"
            apply_op(edited_df, desc, "# Inline edit applied via the spreadsheet editor (add/update/delete rows)")

    st.divider()
    st.subheader("➕ Add a single row")
    with st.form("add_row_form"):
        col_list = df.columns.tolist()
        new_vals = {}
        cols_per_row = 3
        for i in range(0, len(col_list), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for j, c in enumerate(col_list[i : i + cols_per_row]):
                new_vals[c] = row_cols[j].text_input(c, key=f"newrow_{c}")
        submitted = st.form_submit_button("Add row")
        if submitted:
            new_row = {c: (cast_value(df[c], new_vals[c]) if new_vals[c] != "" else np.nan) for c in col_list}
            new_df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            code = f"df = pd.concat([df, pd.DataFrame([{new_row}])], ignore_index=True)"
            apply_op(new_df, "Added a new row", code)

    st.divider()
    st.subheader("🗑️ Delete rows")
    method = st.radio("Delete by", ["Row index", "Condition"], horizontal=True, key="del_method")
    if method == "Row index":
        idxs = st.multiselect("Select row index/indices to delete", df.index.tolist(), key="del_idxs")
        if st.button("Delete selected rows", key="apply_del_idx"):
            if idxs:
                new_df = df.drop(index=idxs)
                code = f"df = df.drop(index={idxs})"
                apply_op(new_df, f"Deleted rows at index {idxs}", code)
            else:
                st.warning("Select at least one row.")
    else:
        col = st.selectbox("Column", df.columns.tolist(), key="del_cond_col")
        op = st.selectbox(
            "Operator",
            ["==", "!=", ">", "<", ">=", "<=", "contains", "starts with", "ends with", "is null", "is not null"],
            key="del_cond_op",
        )
        val = None
        if op not in ("is null", "is not null"):
            val = st.text_input("Value", key="del_cond_val")
        if st.button("Delete matching rows", key="apply_del_cond"):
            try:
                mask = build_condition_mask(df, col, op, val)
                new_df = df[~mask]
                code = f"df = df[~({mask_expr_code(col, op, val)})]"
                apply_op(new_df, f"Deleted rows where {col} {op} {val if val is not None else ''}", code)
            except Exception as e:
                st.error(f"Could not delete rows: {e}")

    st.divider()
    st.subheader("🔎 Find & Replace")
    scope = st.selectbox("Column(s)", ["All columns"] + df.columns.tolist(), key="fr_scope")
    fc1, fc2 = st.columns(2)
    with fc1:
        find_val = st.text_input("Find", key="fr_find")
    with fc2:
        replace_val = st.text_input("Replace with", key="fr_replace")
    match_case = st.checkbox("Match case", value=False, key="fr_case")
    if st.button("Apply find & replace", key="apply_findreplace"):
        if not find_val:
            st.warning("Enter a value to find.")
        else:
            new_df = df.copy()
            target_cols = df.columns.tolist() if scope == "All columns" else [scope]
            flags = 0 if match_case else re.IGNORECASE
            pattern = re.escape(find_val)
            for c in target_cols:
                new_df[c] = new_df[c].astype(str).str.replace(pattern, replace_val, regex=True, flags=flags)
            code = "\n".join(
                f"df['{c}'] = df['{c}'].astype(str).str.replace(re.escape('{find_val}'), '{replace_val}', regex=True"
                + (")" if match_case else ", flags=re.IGNORECASE)")
                for c in target_cols
            )
            apply_op(new_df, f"Find & replace '{find_val}' → '{replace_val}' in {target_cols}", "import re\n" + code)


# --------------------------------------------------------------------------
# PAGE: Data Cleaning
# --------------------------------------------------------------------------
def page_cleaning():
    df = get_current_df()
    page_header("🧹", "Data Cleaning", "Handle missing values, duplicates, renames, dtypes, and whitespace.")

    with st.expander("Drop missing values", expanded=False):
        subset = st.multiselect("Consider only these columns (optional)", df.columns.tolist(), key="dropna_subset")
        how = st.radio("Drop rows where", ["Any selected value is missing", "All selected values are missing"], key="dropna_how")
        if st.button("Apply drop NA", key="apply_dropna"):
            how_arg = "any" if how.startswith("Any") else "all"
            new_df = df.dropna(subset=subset or None, how=how_arg)
            code = f"df = df.dropna(subset={subset or None}, how='{how_arg}')"
            apply_op(new_df, f"Dropped rows with missing values ({how_arg}, subset={subset or 'all columns'})", code)

    with st.expander("Fill missing values"):
        col = st.selectbox("Column", df.columns.tolist(), key="fillna_col")
        method = st.selectbox("Fill method", ["Constant value", "Forward fill", "Backward fill", "Mean", "Median", "Mode"], key="fillna_method")
        const_val = None
        if method == "Constant value":
            const_val = st.text_input("Value to fill with", key="fillna_const")
        if st.button("Apply fill NA", key="apply_fillna"):
            new_df = df.copy()
            if method == "Constant value":
                new_df[col] = new_df[col].fillna(cast_value(new_df[col], const_val))
                desc = f"Filled NA in '{col}' with value '{const_val}'"
                code = f"df['{col}'] = df['{col}'].fillna({const_val!r})"
            elif method == "Forward fill":
                new_df[col] = new_df[col].ffill()
                desc = f"Forward-filled NA in '{col}'"
                code = f"df['{col}'] = df['{col}'].ffill()"
            elif method == "Backward fill":
                new_df[col] = new_df[col].bfill()
                desc = f"Backward-filled NA in '{col}'"
                code = f"df['{col}'] = df['{col}'].bfill()"
            elif method == "Mean":
                new_df[col] = new_df[col].fillna(new_df[col].mean())
                desc = f"Filled NA in '{col}' with mean"
                code = f"df['{col}'] = df['{col}'].fillna(df['{col}'].mean())"
            elif method == "Median":
                new_df[col] = new_df[col].fillna(new_df[col].median())
                desc = f"Filled NA in '{col}' with median"
                code = f"df['{col}'] = df['{col}'].fillna(df['{col}'].median())"
            else:
                mode = new_df[col].mode()
                fill = mode.iloc[0] if len(mode) else None
                new_df[col] = new_df[col].fillna(fill)
                desc = f"Filled NA in '{col}' with mode ({fill})"
                code = f"df['{col}'] = df['{col}'].fillna(df['{col}'].mode().iloc[0])"
            apply_op(new_df, desc, code)

    with st.expander("Drop duplicate rows"):
        subset = st.multiselect("Consider only these columns (optional)", df.columns.tolist(), key="dupe_subset")
        keep = st.selectbox("Which duplicate to keep", ["first", "last", "None (drop all)"], key="dupe_keep")
        if st.button("Apply drop duplicates", key="apply_dupes"):
            keep_arg = False if keep.startswith("None") else keep
            before_n = len(df)
            new_df = df.drop_duplicates(subset=subset or None, keep=keep_arg)
            code = f"df = df.drop_duplicates(subset={subset or None}, keep={keep_arg!r})"
            apply_op(new_df, f"Dropped {before_n - len(new_df)} duplicate rows (keep={keep})", code)

    with st.expander("Rename columns"):
        col_to_rename = st.selectbox("Column", df.columns.tolist(), key="rename_col")
        new_name = st.text_input("New name", key="rename_new")
        if st.button("Apply rename", key="apply_rename"):
            if new_name:
                new_df = df.rename(columns={col_to_rename: new_name})
                code = f"df = df.rename(columns={{'{col_to_rename}': '{new_name}'}})"
                apply_op(new_df, f"Renamed column '{col_to_rename}' → '{new_name}'", code)
            else:
                st.warning("Please enter a new column name.")

    with st.expander("Change column data type"):
        col = st.selectbox("Column", df.columns.tolist(), key="dtype_col")
        target = st.selectbox("Target type", ["int", "float", "str", "datetime", "category", "bool"], key="dtype_target")
        if st.button("Apply dtype change", key="apply_dtype"):
            new_df = df.copy()
            try:
                if target == "int":
                    new_df[col] = pd.to_numeric(new_df[col], errors="coerce").astype("Int64")
                    code = f"df['{col}'] = pd.to_numeric(df['{col}'], errors='coerce').astype('Int64')"
                elif target == "float":
                    new_df[col] = pd.to_numeric(new_df[col], errors="coerce")
                    code = f"df['{col}'] = pd.to_numeric(df['{col}'], errors='coerce')"
                elif target == "str":
                    new_df[col] = new_df[col].astype(str)
                    code = f"df['{col}'] = df['{col}'].astype(str)"
                elif target == "datetime":
                    new_df[col] = pd.to_datetime(new_df[col], errors="coerce")
                    code = f"df['{col}'] = pd.to_datetime(df['{col}'], errors='coerce')"
                elif target == "category":
                    new_df[col] = new_df[col].astype("category")
                    code = f"df['{col}'] = df['{col}'].astype('category')"
                elif target == "bool":
                    new_df[col] = new_df[col].astype(bool)
                    code = f"df['{col}'] = df['{col}'].astype(bool)"
                apply_op(new_df, f"Converted '{col}' to {target}", code)
            except Exception as e:
                st.error(f"Could not convert: {e}")

    with st.expander("Strip whitespace from text columns"):
        text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
        cols = st.multiselect("Columns", text_cols, default=text_cols, key="strip_cols")
        if st.button("Apply strip", key="apply_strip"):
            new_df = df.copy()
            for c in cols:
                new_df[c] = new_df[c].astype(str).str.strip()
            code = "\n".join(f"df['{c}'] = df['{c}'].astype(str).str.strip()" for c in cols)
            apply_op(new_df, f"Stripped whitespace from {cols}", code)


# --------------------------------------------------------------------------
# PAGE: Transformations & Selection (filter, sort, select columns, merge)
# --------------------------------------------------------------------------
def page_transform_select():
    df = get_current_df()
    page_header("🔀", "Transformations & Selection", "Filter rows, sort, pick columns, and combine with another file.")

    st.subheader("🔍 Filter rows")
    n_conditions = st.number_input("Number of conditions", 1, 5, 1, key="n_conditions")
    combine_logic = st.radio("Combine conditions with", ["AND (all must match)", "OR (any can match)"], key="filter_combine", horizontal=True)

    conditions = []
    for i in range(int(n_conditions)):
        c1, c2, c3 = st.columns([2, 2, 3])
        with c1:
            col = st.selectbox(f"Column #{i+1}", df.columns.tolist(), key=f"filter_col_{i}")
        with c2:
            op = st.selectbox(
                "Operator",
                ["==", "!=", ">", "<", ">=", "<=", "contains", "starts with", "ends with", "in list", "is null", "is not null"],
                key=f"filter_op_{i}",
            )
        with c3:
            if op in ("is null", "is not null"):
                val = None
                st.text_input("Value", value="(not needed)", disabled=True, key=f"filter_val_{i}")
            else:
                val = st.text_input("Value" + (" (comma separated)" if op == "in list" else ""), key=f"filter_val_{i}")
        conditions.append((col, op, val))

    if st.button("Apply filter", key="apply_filter"):
        try:
            mask = None
            code_parts = []
            for col, op, val in conditions:
                cond_mask = build_condition_mask(df, col, op, val)
                code_parts.append(mask_expr_code(col, op, val))
                if mask is None:
                    mask = cond_mask
                else:
                    mask = (mask & cond_mask) if combine_logic.startswith("AND") else (mask | cond_mask)
            new_df = df[mask]
            joiner = " & " if combine_logic.startswith("AND") else " | "
            code = "df = df[" + joiner.join(f"({c})" for c in code_parts) + "]"
            desc = f"Filtered rows ({combine_logic.split(' ')[0]}): " + "; ".join(
                f"{c} {o} {v}" for c, o, v in conditions
            )
            apply_op(new_df, desc, code)
        except Exception as e:
            st.error(f"Could not apply filter: {e}")

    st.divider()
    st.subheader("↕️ Sort rows")
    sort_cols = st.multiselect("Sort by column(s), in priority order", df.columns.tolist(), key="sort_cols")
    orders = []
    for c in sort_cols:
        order = st.selectbox(f"Order for '{c}'", ["Ascending", "Descending"], key=f"sort_order_{c}")
        orders.append(order == "Ascending")
    if st.button("Apply sort", key="apply_sort"):
        if sort_cols:
            new_df = df.sort_values(by=sort_cols, ascending=orders)
            code = f"df = df.sort_values(by={sort_cols}, ascending={orders})"
            apply_op(new_df, f"Sorted by {list(zip(sort_cols, orders))}", code)
        else:
            st.warning("Select at least one column to sort by.")

    st.divider()
    st.subheader("🧮 Select / drop columns")
    mode = st.radio("Mode", ["Keep only selected columns", "Drop selected columns"], key="colsel_mode", horizontal=True)
    cols = st.multiselect("Columns", df.columns.tolist(), key="colsel_cols")
    if st.button("Apply column selection", key="apply_colsel"):
        if not cols:
            st.warning("Select at least one column.")
        elif mode.startswith("Keep"):
            new_df = df[cols]
            code = f"df = df[{cols}]"
            apply_op(new_df, f"Kept only columns {cols}", code)
        else:
            new_df = df.drop(columns=cols)
            code = f"df = df.drop(columns={cols})"
            apply_op(new_df, f"Dropped columns {cols}", code)

    st.divider()
    st.subheader("🔗 Combine with a second file")
    second_upload = st.file_uploader("Upload second file", type=["csv", "tsv", "txt", "xlsx", "xls", "json", "parquet"], key="second_uploader")
    if second_upload is not None:
        raw = second_upload.getvalue()
        ext = second_upload.name.split(".")[-1].lower()
        try:
            if ext in ("csv", "tsv", "txt"):
                second_df, _ = load_delimited(raw, forced_delimiter="\t" if ext == "tsv" else None)
            elif ext in ("xlsx", "xls"):
                second_df = pd.read_excel(io.BytesIO(raw))
            elif ext == "json":
                second_df, _ = load_json(raw)
            else:
                second_df, _ = load_parquet(raw)
            st.session_state.second_file_df = second_df
            st.session_state.second_file_name = second_upload.name
        except Exception as e:
            st.error(f"Could not read second file: {e}")

    second_df = st.session_state.second_file_df
    if second_df is None:
        st.info("Upload a second file above to enable merge/concat.")
        return

    st.caption(f"Second file loaded: `{st.session_state.second_file_name}` — {second_df.shape[0]} rows × {second_df.shape[1]} cols")
    st.dataframe(second_df.head(5), use_container_width=True)

    mode2 = st.radio("Combine mode", ["Merge (join on key columns)", "Concatenate (stack rows or columns)"], key="merge_mode")

    if mode2.startswith("Merge"):
        left_on = st.multiselect("Left key column(s) (current data)", df.columns.tolist(), key="merge_left")
        right_on = st.multiselect("Right key column(s) (second file)", second_df.columns.tolist(), key="merge_right")
        how = st.selectbox("Join type", ["inner", "left", "right", "outer"], key="merge_how")
        if st.button("Apply merge", key="apply_merge"):
            if not left_on or not right_on or len(left_on) != len(right_on):
                st.warning("Select matching key columns on both sides (same count).")
            else:
                try:
                    new_df = df.merge(second_df, left_on=left_on, right_on=right_on, how=how, suffixes=("", "_2"))
                    code = (
                        f"second_df = pd.read_csv('{st.session_state.second_file_name}')  # or appropriate reader\n"
                        f"df = df.merge(second_df, left_on={left_on}, right_on={right_on}, how='{how}', suffixes=('', '_2'))"
                    )
                    apply_op(new_df, f"Merged with '{st.session_state.second_file_name}' on {left_on}↔{right_on} ({how} join)", code)
                except Exception as e:
                    st.error(f"Could not merge: {e}")
    else:
        axis = st.radio("Stack direction", ["Rows (axis=0)", "Columns (axis=1)"], key="concat_axis")
        ignore_index = st.checkbox("Reset index", value=True, key="concat_ignore")
        if st.button("Apply concat", key="apply_concat"):
            try:
                axis_n = 0 if axis.startswith("Rows") else 1
                new_df = pd.concat([df, second_df], axis=axis_n, ignore_index=ignore_index if axis_n == 0 else False)
                code = (
                    f"second_df = pd.read_csv('{st.session_state.second_file_name}')  # or appropriate reader\n"
                    f"df = pd.concat([df, second_df], axis={axis_n}, ignore_index={ignore_index if axis_n == 0 else False})"
                )
                apply_op(new_df, f"Concatenated with '{st.session_state.second_file_name}' ({axis})", code)
            except Exception as e:
                st.error(f"Could not concatenate: {e}")


# --------------------------------------------------------------------------
# PAGE: Statistics & GroupBy
# --------------------------------------------------------------------------
def page_statistics_groupby():
    df = get_current_df()
    page_header("📊", "Statistics & GroupBy", "Describe, correlate, count values, group, and pivot your data.")

    st.subheader("📈 Describe")
    include_all = st.checkbox("Include non-numeric columns", value=False, key="desc_all")
    st.dataframe(df.describe(include="all" if include_all else None), use_container_width=True)

    st.subheader("🔗 Correlation matrix")
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        st.info("Need at least two numeric columns for a correlation matrix.")
    else:
        corr = numeric_df.corr()
        st.dataframe(corr.style.background_gradient(cmap="coolwarm", axis=None).format("{:.2f}"), use_container_width=True)

    st.subheader("🔢 Value counts")
    col = st.selectbox("Column", df.columns.tolist(), key="vc_col")
    top_n = st.slider("Show top N", 5, 50, 10, key="vc_topn")
    vc = df[col].value_counts().head(top_n)
    st.bar_chart(vc)
    st.dataframe(vc.rename("count").reset_index().rename(columns={"index": col}), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🧩 Group by + aggregate")
    group_cols = st.multiselect("Group by column(s)", df.columns.tolist(), key="gb_group")
    agg_cols = st.multiselect("Column(s) to aggregate", df.columns.tolist(), key="gb_aggcols")
    agg_funcs = st.multiselect("Aggregation function(s)", ["sum", "mean", "count", "min", "max", "median", "std", "nunique"], key="gb_funcs")
    if st.button("Apply group by", key="apply_gb"):
        if not group_cols or not agg_cols or not agg_funcs:
            st.warning("Select group-by column(s), aggregate column(s), and at least one function.")
        else:
            try:
                new_df = df.groupby(group_cols)[agg_cols].agg(agg_funcs).reset_index()
                new_df.columns = ["_".join([c for c in col_ if c]).strip("_") if isinstance(col_, tuple) else col_ for col_ in new_df.columns]
                code = f"df = df.groupby({group_cols})[{agg_cols}].agg({agg_funcs}).reset_index()"
                apply_op(new_df, f"Grouped by {group_cols}, aggregated {agg_cols} with {agg_funcs}", code)
            except Exception as e:
                st.error(f"Could not aggregate: {e}")

    st.divider()
    st.subheader("📐 Pivot table")
    index_cols = st.multiselect("Index (rows)", df.columns.tolist(), key="pv_index")
    col_cols = st.multiselect("Columns (optional)", df.columns.tolist(), key="pv_columns")
    val_cols = st.multiselect("Values", df.columns.tolist(), key="pv_values")
    pv_func = st.selectbox("Aggregation function", ["mean", "sum", "count", "min", "max", "median"], key="pv_func")
    if st.button("Apply pivot table", key="apply_pivot"):
        if not index_cols or not val_cols:
            st.warning("Select at least an index and a values column.")
        else:
            try:
                new_df = pd.pivot_table(
                    df, index=index_cols, columns=col_cols or None, values=val_cols, aggfunc=pv_func
                ).reset_index()
                code = f"df = pd.pivot_table(df, index={index_cols}, columns={col_cols or None}, values={val_cols}, aggfunc='{pv_func}').reset_index()"
                apply_op(new_df, f"Pivot table (index={index_cols}, columns={col_cols}, values={val_cols}, func={pv_func})", code)
            except Exception as e:
                st.error(f"Could not build pivot table: {e}")


# --------------------------------------------------------------------------
# PAGE: Feature Engineering (computed columns, one-hot, binning)
# --------------------------------------------------------------------------
def page_feature_engineering():
    df = get_current_df()
    page_header("🛠️", "Feature Engineering", "Create computed columns, encode categories, and bin numeric data.")

    with st.expander("➕ Add a computed column", expanded=True):
        st.caption(
            "Use a pandas-style expression referencing existing column names, e.g. "
            "`price * quantity` or `col_a + col_b`."
        )
        new_col_name = st.text_input("New column name", key="calc_col_name")
        expression = st.text_input("Expression", key="calc_expr")
        if st.button("Add column", key="apply_calc"):
            if not new_col_name or not expression:
                st.warning("Please provide both a column name and an expression.")
            else:
                try:
                    new_df = df.copy()
                    new_df[new_col_name] = new_df.eval(expression)
                    code = f"df['{new_col_name}'] = df.eval('{expression}')"
                    apply_op(new_df, f"Added computed column '{new_col_name}' = {expression}", code)
                except Exception as e:
                    st.error(f"Could not evaluate expression: {e}")

    with st.expander("🎯 One-hot encode a column"):
        cat_cols = df.columns.tolist()
        col = st.selectbox("Column to encode", cat_cols, key="ohe_col")
        prefix = st.text_input("Prefix for new columns", value=col, key="ohe_prefix")
        drop_original = st.checkbox("Drop original column", value=True, key="ohe_drop")
        if st.button("Apply one-hot encoding", key="apply_ohe"):
            new_df = df.copy()
            dummies = pd.get_dummies(new_df[col], prefix=prefix)
            new_df = pd.concat([new_df, dummies], axis=1)
            code = f"dummies = pd.get_dummies(df['{col}'], prefix='{prefix}')\ndf = pd.concat([df, dummies], axis=1)"
            if drop_original:
                new_df = new_df.drop(columns=[col])
                code += f"\ndf = df.drop(columns=['{col}'])"
            apply_op(new_df, f"One-hot encoded '{col}' into {len(dummies.columns)} columns", code)

    with st.expander("📦 Bin a numeric column"):
        num_cols = df.select_dtypes(include="number").columns.tolist()
        if not num_cols:
            st.info("No numeric columns available to bin.")
        else:
            col = st.selectbox("Column", num_cols, key="bin_col")
            n_bins = st.number_input("Number of bins", 2, 50, 4, key="bin_n")
            new_col_name = st.text_input("New column name", value=f"{col}_binned", key="bin_newname")
            if st.button("Apply binning", key="apply_bin"):
                new_df = df.copy()
                new_df[new_col_name] = pd.cut(new_df[col], bins=int(n_bins))
                code = f"df['{new_col_name}'] = pd.cut(df['{col}'], bins={int(n_bins)})"
                apply_op(new_df, f"Binned '{col}' into {n_bins} bins → '{new_col_name}'", code)


# --------------------------------------------------------------------------
# PAGE: Date & String Operations
# --------------------------------------------------------------------------
def page_date_string():
    df = get_current_df()
    page_header("🔤", "Date & String Operations", "Clean and reshape text columns; parse and extract from dates.")

    with st.expander("🔤 Apply a string function", expanded=True):
        text_cols = df.columns.tolist()
        col = st.selectbox("Column", text_cols, key="strf_col")
        func = st.selectbox("Function", ["upper", "lower", "title", "strip", "length", "replace"], key="strf_func")
        in_place = st.checkbox("Overwrite column (uncheck to create a new column)", value=False, key="strf_inplace")
        old_val, new_val = "", ""
        if func == "replace":
            old_val = st.text_input("Text to find", key="strf_old")
            new_val = st.text_input("Replace with", key="strf_new")
        if st.button("Apply string function", key="apply_strf"):
            new_df = df.copy()
            target = col if in_place else f"{col}_{func}"
            s = new_df[col].astype(str)
            if func == "upper":
                result = s.str.upper()
                code = f"df['{target}'] = df['{col}'].astype(str).str.upper()"
            elif func == "lower":
                result = s.str.lower()
                code = f"df['{target}'] = df['{col}'].astype(str).str.lower()"
            elif func == "title":
                result = s.str.title()
                code = f"df['{target}'] = df['{col}'].astype(str).str.title()"
            elif func == "strip":
                result = s.str.strip()
                code = f"df['{target}'] = df['{col}'].astype(str).str.strip()"
            elif func == "length":
                result = s.str.len()
                code = f"df['{target}'] = df['{col}'].astype(str).str.len()"
            else:
                result = s.str.replace(old_val, new_val, regex=False)
                code = f"df['{target}'] = df['{col}'].astype(str).str.replace('{old_val}', '{new_val}', regex=False)"
            new_df[target] = result
            apply_op(new_df, f"Applied '{func}' to '{col}' → '{target}'", code)

    with st.expander("📅 Apply a date function", expanded=True):
        col = st.selectbox("Column", df.columns.tolist(), key="datef_col")
        part = st.selectbox("Extract", ["Convert to datetime only", "Year", "Month", "Day", "Weekday name", "Quarter"], key="datef_part")
        if st.button("Apply date function", key="apply_datef"):
            new_df = df.copy()
            try:
                parsed = pd.to_datetime(new_df[col], errors="coerce")
                if part == "Convert to datetime only":
                    new_df[col] = parsed
                    desc = f"Converted '{col}' to datetime"
                    code = f"df['{col}'] = pd.to_datetime(df['{col}'], errors='coerce')"
                else:
                    target = f"{col}_{part.lower().replace(' ', '_')}"
                    if part == "Year":
                        new_df[target] = parsed.dt.year
                        accessor = "dt.year"
                    elif part == "Month":
                        new_df[target] = parsed.dt.month
                        accessor = "dt.month"
                    elif part == "Day":
                        new_df[target] = parsed.dt.day
                        accessor = "dt.day"
                    elif part == "Weekday name":
                        new_df[target] = parsed.dt.day_name()
                        accessor = "dt.day_name()"
                    elif part == "Quarter":
                        new_df[target] = parsed.dt.quarter
                        accessor = "dt.quarter"
                    desc = f"Extracted {part} from '{col}' → '{target}'"
                    code = f"df['{target}'] = pd.to_datetime(df['{col}'], errors='coerce').{accessor}"
                apply_op(new_df, desc, code)
            except Exception as e:
                st.error(f"Could not process dates: {e}")


# --------------------------------------------------------------------------
# PAGE: Data Visualizations
# --------------------------------------------------------------------------
def page_visualizations():
    df = get_current_df()
    page_header("📈", "Data Visualizations", "Explore your dataset visually before exporting.")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    all_cols = df.columns.tolist()

    chart_type = st.selectbox(
        "Chart type",
        ["Histogram", "Bar chart (value counts)", "Line chart", "Scatter plot", "Box plot", "Correlation heatmap"],
    )

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "ggplot")

    if chart_type == "Histogram":
        if not numeric_cols:
            st.info("No numeric columns available.")
            return
        col = st.selectbox("Column", numeric_cols, key="viz_hist_col")
        bins = st.slider("Bins", 5, 100, 20, key="viz_hist_bins")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(df[col].dropna(), bins=bins, color="#4c72b0", edgecolor="white")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        ax.set_title(f"Distribution of {col}")
        st.pyplot(fig)

    elif chart_type == "Bar chart (value counts)":
        col = st.selectbox("Column", all_cols, key="viz_bar_col")
        top_n = st.slider("Top N categories", 3, 50, 10, key="viz_bar_topn")
        vc = df[col].value_counts().head(top_n)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(vc.index.astype(str), vc.values, color="#dd8452")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.set_title(f"Top {top_n} values in {col}")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig)

    elif chart_type == "Line chart":
        y_cols = st.multiselect("Y column(s)", numeric_cols, key="viz_line_y")
        x_col = st.selectbox("X column (optional — index used if none)", ["(index)"] + all_cols, key="viz_line_x")
        if y_cols:
            plot_df = df[y_cols].copy()
            if x_col != "(index)":
                plot_df.index = df[x_col]
            st.line_chart(plot_df)
        else:
            st.info("Select at least one numeric column for the Y axis.")

    elif chart_type == "Scatter plot":
        if len(numeric_cols) < 2:
            st.info("Need at least two numeric columns for a scatter plot.")
            return
        x_col = st.selectbox("X column", numeric_cols, key="viz_scatter_x")
        y_col = st.selectbox("Y column", [c for c in numeric_cols if c != x_col] or numeric_cols, key="viz_scatter_y")
        color_col = st.selectbox("Color by (optional)", ["(none)"] + all_cols, key="viz_scatter_color")
        fig, ax = plt.subplots(figsize=(7, 4))
        if color_col != "(none)":
            categories = df[color_col].astype(str)
            for cat in categories.unique():
                sub = df[categories == cat]
                ax.scatter(sub[x_col], sub[y_col], label=str(cat), alpha=0.75, s=30)
            ax.legend(title=color_col, fontsize=8)
        else:
            ax.scatter(df[x_col], df[y_col], color="#55a868", alpha=0.75, s=30)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"{y_col} vs {x_col}")
        st.pyplot(fig)

    elif chart_type == "Box plot":
        if not numeric_cols:
            st.info("No numeric columns available.")
            return
        col = st.selectbox("Numeric column", numeric_cols, key="viz_box_col")
        group_col = st.selectbox("Group by (optional)", ["(none)"] + all_cols, key="viz_box_group")
        fig, ax = plt.subplots(figsize=(7, 4))
        if group_col != "(none)":
            groups = df[group_col].astype(str).unique().tolist()[:15]
            data = [df.loc[df[group_col].astype(str) == g, col].dropna() for g in groups]
            ax.boxplot(data, tick_labels=groups)
            plt.xticks(rotation=45, ha="right")
        else:
            ax.boxplot(df[col].dropna())
            ax.set_xticklabels([col])
        ax.set_ylabel(col)
        ax.set_title(f"Box plot of {col}")
        st.pyplot(fig)

    elif chart_type == "Correlation heatmap":
        if len(numeric_cols) < 2:
            st.info("Need at least two numeric columns for a correlation heatmap.")
            return
        corr = df[numeric_cols].corr()
        fig, ax = plt.subplots(figsize=(1 + 0.6 * len(numeric_cols), 1 + 0.6 * len(numeric_cols)))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(numeric_cols)))
        ax.set_yticks(range(len(numeric_cols)))
        ax.set_xticklabels(numeric_cols, rotation=45, ha="right")
        ax.set_yticklabels(numeric_cols)
        for i in range(len(numeric_cols)):
            for j in range(len(numeric_cols)):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="black")
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title("Correlation heatmap")
        st.pyplot(fig)


# --------------------------------------------------------------------------
# PAGE: Export & Code Log
# --------------------------------------------------------------------------
def page_export_codelog():
    df = get_current_df()
    page_header("💾", "Export & Code Log", "Download your edited data, and the equivalent pandas script.")

    st.subheader("💾 Export current dataset")
    fmt = st.selectbox("Format", ["CSV", "Excel", "JSON", "Parquet"], key="export_fmt")
    filename_base = st.session_state.original_filename.rsplit(".", 1)[0] if st.session_state.original_filename else "data"
    mime, ext = EXT_MIME[fmt]

    try:
        data_bytes = convert_df_to_bytes(df, fmt)
        st.download_button(
            f"⬇️ Download as {fmt}",
            data=data_bytes,
            file_name=f"{filename_base}_edited.{ext}",
            mime=mime,
            type="primary",
        )
    except Exception as e:
        st.error(f"Could not export: {e}")

    st.divider()
    st.subheader("📜 Operation log")
    log_rows = [{"step": i, "time": h["time"], "description": h["desc"]} for i, h in enumerate(st.session_state.history)]
    log_df = pd.DataFrame(log_rows)
    st.dataframe(log_df, use_container_width=True, hide_index=True)

    lc1, lc2 = st.columns(2)
    with lc1:
        st.download_button(
            "⬇️ Download log as CSV",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{filename_base}_operation_log.csv",
            mime="text/csv",
        )
    with lc2:
        st.download_button(
            "⬇️ Download log as JSON",
            data=json.dumps(log_rows, indent=2).encode("utf-8"),
            file_name=f"{filename_base}_operation_log.json",
            mime="application/json",
        )

    st.divider()
    st.subheader("🧾 Equivalent pandas code")
    st.caption("Every operation you applied, translated into a runnable pandas script.")
    code_lines = ["import pandas as pd", ""]
    for h in st.session_state.history:
        code_lines.append(f"# {h['desc']}")
        code_lines.append(h["code"])
        code_lines.append("")
    full_script = "\n".join(code_lines)
    st.code(full_script, language="python")
    st.download_button(
        "⬇️ Download as .py script",
        data=full_script.encode("utf-8"),
        file_name=f"{filename_base}_pipeline.py",
        mime="text/x-python",
    )

    st.divider()
    st.subheader("📁 Original file")
    st.caption("Your original upload is never modified and is always available for download.")
    st.download_button(
        "⬇️ Download original file",
        data=st.session_state.original_bytes,
        file_name=st.session_state.original_filename,
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
PAGE_FUNCS = {
    "Data Overview": page_overview,
    "Add / Update / Delete": page_row_editor,
    "Data Cleaning": page_cleaning,
    "Transformations & Selection": page_transform_select,
    "Statistics & GroupBy": page_statistics_groupby,
    "Feature Engineering": page_feature_engineering,
    "Date & String Operations": page_date_string,
    "Data Visualizations": page_visualizations,
    "Export & Code Log": page_export_codelog,
}


def main():
    init_session()
    inject_css()
    render_sidebar()

    if not st.session_state.loaded:
        render_upload_screen()
        return

    st.markdown(
        """
        <div class="app-header">
            <h1>🐼 Pandas Playground</h1>
            <p>Point-and-click pandas — clean, transform, visualize, and export your data.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    PAGE_FUNCS[st.session_state.nav_page]()


if __name__ == "__main__":
    main()
