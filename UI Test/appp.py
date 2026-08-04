"""
Pandas Playground — Universal Pandas Data Editor
A Streamlit app that lets you upload any tabular file, apply pandas
operations through a point-and-click UI, track every change, and export
the result — while always keeping the original file safe and downloadable.

Run with:  streamlit run app.py
"""

import io
import csv
import json
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

try:
    import chardet
    HAS_CHARDET = True
except ImportError:
    HAS_CHARDET = False


# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Pandas Playground",
    page_icon="🐼",
    layout="wide",
)

FALLBACK_ENCODINGS = ["utf-8", "utf-8-sig", "latin1", "cp1252"]


# --------------------------------------------------------------------------
# Low level helpers: file detection & loading
# --------------------------------------------------------------------------
def detect_encoding(raw_bytes: bytes) -> str:
    """Best-effort encoding detection with graceful fallback."""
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
    """Best-effort delimiter detection for CSV/TXT files."""
    try:
        dialect = csv.Sniffer().sniff(text_sample, delimiters=[",", ";", "\t", "|"])
        return dialect.delimiter
    except Exception:
        # Fall back to the most frequent common delimiter in the sample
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
        # try line-delimited json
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
        "history": [],          # list of {"df", "desc", "time"}
        "history_index": -1,
        "original_bytes": None,
        "original_filename": None,
        "second_file_df": None,
        "second_file_name": None,
        "pending_upload_name": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_current_df() -> pd.DataFrame:
    return st.session_state.history[st.session_state.history_index]["df"]


def apply_op(new_df: pd.DataFrame, desc: str):
    """Push a new state onto the history stack (truncating any redo branch)."""
    st.session_state.history = st.session_state.history[: st.session_state.history_index + 1]
    st.session_state.history.append(
        {"df": new_df.reset_index(drop=True) if isinstance(new_df, pd.DataFrame) else new_df,
         "desc": desc,
         "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    )
    st.session_state.history_index += 1
    st.success(f"✅ Applied: {desc}")
    st.rerun()


def start_fresh(df: pd.DataFrame, raw_bytes: bytes, filename: str, extra_desc: str = ""):
    st.session_state.history = [
        {"df": df.reset_index(drop=True), "desc": f"Original file loaded{extra_desc}",
         "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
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


# --------------------------------------------------------------------------
# UI: Sidebar (always visible controls)
# --------------------------------------------------------------------------
def render_sidebar():
    st.sidebar.title("🐼 Pandas Playground")

    if not st.session_state.loaded:
        st.sidebar.info("Upload a file to get started.")
        return

    st.sidebar.markdown(f"**File:** `{st.session_state.original_filename}`")
    df_now = get_current_df()
    st.sidebar.caption(f"Current shape: {df_now.shape[0]} rows × {df_now.shape[1]} cols")

    st.sidebar.divider()
    st.sidebar.subheader("Session controls")

    c1, c2 = st.sidebar.columns(2)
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

    if st.sidebar.button("🔄 Reset to Original", use_container_width=True):
        apply_op(st.session_state.history[0]["df"].copy(), "Reset to original")

    if st.sidebar.button("🗑️ Start Over (new file)", use_container_width=True):
        reset_all()
        st.rerun()

    st.sidebar.download_button(
        "⬇️ Download Original File",
        data=st.session_state.original_bytes,
        file_name=st.session_state.original_filename,
        use_container_width=True,
    )

    st.sidebar.divider()
    st.sidebar.subheader("📜 Operation history")
    with st.sidebar.container(height=280):
        for i, h in enumerate(st.session_state.history):
            marker = "👉" if i == st.session_state.history_index else "&nbsp;&nbsp;"
            st.sidebar.markdown(f"{marker} `{h['time']}` — {h['desc']}", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# UI: Upload screen (shown before any file is loaded)
# --------------------------------------------------------------------------
def render_upload_screen():
    st.title("🐼 Pandas Playground")
    st.write(
        "Upload any tabular file, clean and transform it with point-and-click "
        "controls, and export the result. Your original file is always kept safe."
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
            start_fresh(df, raw_bytes, uploaded.name, extra_desc=f" (sheet: {sheet})")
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
            start_fresh(df, raw_bytes, uploaded.name)
            st.rerun()

    elif ext == "json":
        try:
            df, meta = load_json(raw_bytes)
        except Exception as e:
            st.error(f"Could not parse JSON file: {e}")
            return
        st.dataframe(df.head(10), use_container_width=True)
        if st.button("Load file", type="primary"):
            start_fresh(df, raw_bytes, uploaded.name)
            st.rerun()

    elif ext == "parquet":
        try:
            df, meta = load_parquet(raw_bytes)
        except Exception as e:
            st.error(f"Could not parse Parquet file: {e}")
            return
        st.dataframe(df.head(10), use_container_width=True)
        if st.button("Load file", type="primary"):
            start_fresh(df, raw_bytes, uploaded.name)
            st.rerun()


# --------------------------------------------------------------------------
# TAB: Overview
# --------------------------------------------------------------------------
def tab_overview():
    df = get_current_df()
    st.subheader("Preview")
    max_rows = len(df)
    if max_rows <= 1:
        n = max_rows
    else:
        slider_max = min(200, max_rows)
        n = st.slider("Rows to preview", 1, slider_max, min(20, slider_max))
    st.dataframe(df.head(n), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", int(df.isna().sum().sum()))

    st.subheader("Column dtypes")
    dtype_df = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values})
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
# TAB: Clean
# --------------------------------------------------------------------------
def tab_clean():
    df = get_current_df()
    st.subheader("🧹 Cleaning operations")

    with st.expander("Drop missing values", expanded=False):
        subset = st.multiselect("Consider only these columns (optional)", df.columns.tolist(), key="dropna_subset")
        how = st.radio("Drop rows where", ["Any selected value is missing", "All selected values are missing"], key="dropna_how")
        if st.button("Apply drop NA", key="apply_dropna"):
            how_arg = "any" if how.startswith("Any") else "all"
            new_df = df.dropna(subset=subset or None, how=how_arg)
            apply_op(new_df, f"Dropped rows with missing values ({how_arg}, subset={subset or 'all columns'})")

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
            elif method == "Forward fill":
                new_df[col] = new_df[col].ffill()
                desc = f"Forward-filled NA in '{col}'"
            elif method == "Backward fill":
                new_df[col] = new_df[col].bfill()
                desc = f"Backward-filled NA in '{col}'"
            elif method == "Mean":
                new_df[col] = new_df[col].fillna(new_df[col].mean())
                desc = f"Filled NA in '{col}' with mean"
            elif method == "Median":
                new_df[col] = new_df[col].fillna(new_df[col].median())
                desc = f"Filled NA in '{col}' with median"
            else:
                mode = new_df[col].mode()
                fill = mode.iloc[0] if len(mode) else None
                new_df[col] = new_df[col].fillna(fill)
                desc = f"Filled NA in '{col}' with mode ({fill})"
            apply_op(new_df, desc)

    with st.expander("Drop duplicate rows"):
        subset = st.multiselect("Consider only these columns (optional)", df.columns.tolist(), key="dupe_subset")
        keep = st.selectbox("Which duplicate to keep", ["first", "last", "None (drop all)"], key="dupe_keep")
        if st.button("Apply drop duplicates", key="apply_dupes"):
            keep_arg = False if keep.startswith("None") else keep
            before_n = len(df)
            new_df = df.drop_duplicates(subset=subset or None, keep=keep_arg)
            apply_op(new_df, f"Dropped {before_n - len(new_df)} duplicate rows (keep={keep})")

    with st.expander("Rename columns"):
        col_to_rename = st.selectbox("Column", df.columns.tolist(), key="rename_col")
        new_name = st.text_input("New name", key="rename_new")
        if st.button("Apply rename", key="apply_rename"):
            if new_name:
                new_df = df.rename(columns={col_to_rename: new_name})
                apply_op(new_df, f"Renamed column '{col_to_rename}' → '{new_name}'")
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
                elif target == "float":
                    new_df[col] = pd.to_numeric(new_df[col], errors="coerce")
                elif target == "str":
                    new_df[col] = new_df[col].astype(str)
                elif target == "datetime":
                    new_df[col] = pd.to_datetime(new_df[col], errors="coerce")
                elif target == "category":
                    new_df[col] = new_df[col].astype("category")
                elif target == "bool":
                    new_df[col] = new_df[col].astype(bool)
                apply_op(new_df, f"Converted '{col}' to {target}")
            except Exception as e:
                st.error(f"Could not convert: {e}")

    with st.expander("Strip whitespace from text columns"):
        text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
        cols = st.multiselect("Columns", text_cols, default=text_cols, key="strip_cols")
        if st.button("Apply strip", key="apply_strip"):
            new_df = df.copy()
            for c in cols:
                new_df[c] = new_df[c].astype(str).str.strip()
            apply_op(new_df, f"Stripped whitespace from {cols}")


# --------------------------------------------------------------------------
# TAB: Filter & Sort
# --------------------------------------------------------------------------
def tab_filter_sort():
    df = get_current_df()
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
            for col, op, val in conditions:
                cond_mask = build_condition_mask(df, col, op, val)
                if mask is None:
                    mask = cond_mask
                else:
                    mask = (mask & cond_mask) if combine_logic.startswith("AND") else (mask | cond_mask)
            new_df = df[mask]
            desc = f"Filtered rows ({combine_logic.split(' ')[0]}): " + "; ".join(
                f"{c} {o} {v}" for c, o, v in conditions
            )
            apply_op(new_df, desc)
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
            apply_op(new_df, f"Sorted by {list(zip(sort_cols, orders))}")
        else:
            st.warning("Select at least one column to sort by.")


# --------------------------------------------------------------------------
# TAB: Transform
# --------------------------------------------------------------------------
def tab_transform():
    df = get_current_df()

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
                    apply_op(new_df, f"Added computed column '{new_col_name}' = {expression}")
                except Exception as e:
                    st.error(f"Could not evaluate expression: {e}")

    with st.expander("🔤 Apply a string function"):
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
            elif func == "lower":
                result = s.str.lower()
            elif func == "title":
                result = s.str.title()
            elif func == "strip":
                result = s.str.strip()
            elif func == "length":
                result = s.str.len()
            else:
                result = s.str.replace(old_val, new_val, regex=False)
            new_df[target] = result
            apply_op(new_df, f"Applied '{func}' to '{col}' → '{target}'")

    with st.expander("📅 Apply a date function"):
        col = st.selectbox("Column", df.columns.tolist(), key="datef_col")
        part = st.selectbox("Extract", ["Convert to datetime only", "Year", "Month", "Day", "Weekday name", "Quarter"], key="datef_part")
        if st.button("Apply date function", key="apply_datef"):
            new_df = df.copy()
            try:
                parsed = pd.to_datetime(new_df[col], errors="coerce")
                if part == "Convert to datetime only":
                    new_df[col] = parsed
                    desc = f"Converted '{col}' to datetime"
                else:
                    target = f"{col}_{part.lower().replace(' ', '_')}"
                    if part == "Year":
                        new_df[target] = parsed.dt.year
                    elif part == "Month":
                        new_df[target] = parsed.dt.month
                    elif part == "Day":
                        new_df[target] = parsed.dt.day
                    elif part == "Weekday name":
                        new_df[target] = parsed.dt.day_name()
                    elif part == "Quarter":
                        new_df[target] = parsed.dt.quarter
                    desc = f"Extracted {part} from '{col}' → '{target}'"
                apply_op(new_df, desc)
            except Exception as e:
                st.error(f"Could not process dates: {e}")

    with st.expander("🎯 One-hot encode a column"):
        cat_cols = df.columns.tolist()
        col = st.selectbox("Column to encode", cat_cols, key="ohe_col")
        prefix = st.text_input("Prefix for new columns", value=col, key="ohe_prefix")
        drop_original = st.checkbox("Drop original column", value=True, key="ohe_drop")
        if st.button("Apply one-hot encoding", key="apply_ohe"):
            new_df = df.copy()
            dummies = pd.get_dummies(new_df[col], prefix=prefix)
            new_df = pd.concat([new_df, dummies], axis=1)
            if drop_original:
                new_df = new_df.drop(columns=[col])
            apply_op(new_df, f"One-hot encoded '{col}' into {len(dummies.columns)} columns")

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
                apply_op(new_df, f"Binned '{col}' into {n_bins} bins → '{new_col_name}'")


# --------------------------------------------------------------------------
# TAB: Aggregate
# --------------------------------------------------------------------------
def tab_aggregate():
    df = get_current_df()

    st.subheader("📊 Group by + aggregate")
    group_cols = st.multiselect("Group by column(s)", df.columns.tolist(), key="gb_group")
    agg_cols = st.multiselect("Column(s) to aggregate", df.columns.tolist(), key="gb_aggcols")
    agg_funcs = st.multiselect("Aggregation function(s)", ["sum", "mean", "count", "min", "max", "median", "std", "nunique"], key="gb_funcs")
    if st.button("Apply group by", key="apply_gb"):
        if not group_cols or not agg_cols or not agg_funcs:
            st.warning("Select group-by column(s), aggregate column(s), and at least one function.")
        else:
            try:
                new_df = df.groupby(group_cols)[agg_cols].agg(agg_funcs).reset_index()
                new_df.columns = ["_".join([c for c in col if c]).strip("_") if isinstance(col, tuple) else col for col in new_df.columns]
                apply_op(new_df, f"Grouped by {group_cols}, aggregated {agg_cols} with {agg_funcs}")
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
                apply_op(new_df, f"Pivot table (index={index_cols}, columns={col_cols}, values={val_cols}, func={pv_func})")
            except Exception as e:
                st.error(f"Could not build pivot table: {e}")


# --------------------------------------------------------------------------
# TAB: Merge / Concat
# --------------------------------------------------------------------------
def tab_merge():
    df = get_current_df()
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

    mode = st.radio("Combine mode", ["Merge (join on key columns)", "Concatenate (stack rows or columns)"], key="merge_mode")

    if mode.startswith("Merge"):
        left_on = st.multiselect("Left key column(s) (current data)", df.columns.tolist(), key="merge_left")
        right_on = st.multiselect("Right key column(s) (second file)", second_df.columns.tolist(), key="merge_right")
        how = st.selectbox("Join type", ["inner", "left", "right", "outer"], key="merge_how")
        if st.button("Apply merge", key="apply_merge"):
            if not left_on or not right_on or len(left_on) != len(right_on):
                st.warning("Select matching key columns on both sides (same count).")
            else:
                try:
                    new_df = df.merge(second_df, left_on=left_on, right_on=right_on, how=how, suffixes=("", "_2"))
                    apply_op(new_df, f"Merged with '{st.session_state.second_file_name}' on {left_on}↔{right_on} ({how} join)")
                except Exception as e:
                    st.error(f"Could not merge: {e}")
    else:
        axis = st.radio("Stack direction", ["Rows (axis=0)", "Columns (axis=1)"], key="concat_axis")
        ignore_index = st.checkbox("Reset index", value=True, key="concat_ignore")
        if st.button("Apply concat", key="apply_concat"):
            try:
                axis_n = 0 if axis.startswith("Rows") else 1
                new_df = pd.concat([df, second_df], axis=axis_n, ignore_index=ignore_index if axis_n == 0 else False)
                apply_op(new_df, f"Concatenated with '{st.session_state.second_file_name}' ({axis})")
            except Exception as e:
                st.error(f"Could not concatenate: {e}")


# --------------------------------------------------------------------------
# TAB: Statistics
# --------------------------------------------------------------------------
def tab_statistics():
    df = get_current_df()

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


# --------------------------------------------------------------------------
# TAB: Export
# --------------------------------------------------------------------------
def tab_export():
    df = get_current_df()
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
    st.subheader("📜 Export operation log")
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
def main():
    init_session()
    render_sidebar()

    if not st.session_state.loaded:
        render_upload_screen()
        return

    st.title("🐼 Pandas Playground")

    tabs = st.tabs([
        "Overview", "🧹 Clean", "🔍 Filter & Sort", "⚙️ Transform",
        "📊 Aggregate", "🔗 Merge", "📈 Statistics", "💾 Export",
    ])
    with tabs[0]:
        tab_overview()
    with tabs[1]:
        tab_clean()
    with tabs[2]:
        tab_filter_sort()
    with tabs[3]:
        tab_transform()
    with tabs[4]:
        tab_aggregate()
    with tabs[5]:
        tab_merge()
    with tabs[6]:
        tab_statistics()
    with tabs[7]:
        tab_export()


if __name__ == "__main__":
    main()