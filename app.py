import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import io
import json
import re
import ast
import warnings
import copy
from datetime import datetime
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")
st.set_page_config(
    page_title="DataClean",
    layout="wide",
    initial_sidebar_state="expanded",
)
def init_session():
    defaults = {
        "page": 1,
        "raw_df": None,
        "working_df": None,
        "filename": None,
        "transform_log": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()
def log_step(operation, params, columns):
    st.session_state["transform_log"].append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "operation": operation,
        "parameters": params,
        "affected_columns": columns,
    })

def get_df():
    return st.session_state.get("working_df")

def set_df(df):
    st.session_state["working_df"] = df.reset_index(drop=True)

def numeric_cols(df):
    return df.select_dtypes(include=np.number).columns.tolist()

def categorical_cols(df):
    return df.select_dtypes(include=["object", "category"]).columns.tolist()

def not_uploaded():
    st.info("📂 Please upload a file on **Page 1 – Upload & Overview** first.")

def safe_run(func, *args, **kwargs):
    try:
        return func(*args, **kwargs), None
    except Exception as e:
        return None, str(e)

@st.cache_data(show_spinner=False)
def load_file(file_bytes, filename):
    ext = filename.rsplit(".", 1)[-1].lower()
    buf = io.BytesIO(file_bytes)
    if ext == "csv":
        return pd.read_csv(buf)
    elif ext == "json":
        return pd.read_json(buf)
    elif ext in ("xls", "xlsx"):
        return pd.read_excel(buf)
    else:
        raise ValueError(f"Unsupported format: {ext}")

@st.cache_data(show_spinner=False)
def compute_profile(df_json):
    df = pd.read_json(io.StringIO(df_json))
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
    dup_count = df.duplicated().sum()
    num_desc = df.describe(include=np.number).T if not df.select_dtypes(include=np.number).empty else pd.DataFrame()
    cat_desc = df.describe(include=["object", "category"]).T if not df.select_dtypes(include=["object", "category"]).empty else pd.DataFrame()
    return missing_df, dup_count, num_desc, cat_desc
with st.sidebar:
    st.markdown("## DataClean")
    st.markdown("---")
    pages = {
        1: "📁 Upload & Overview",
        2: "🔧 Cleaning & Prep",
        3: "📊 Visualization",
        4: "💾 Export & Report",
    }
    for num, label in pages.items():
        active = st.session_state["page"] == num
        btn_style = "primary" if active else "secondary"
        if st.button(label, key=f"nav_{num}", use_container_width=True, type=btn_style):
            st.session_state["page"] = num
            st.rerun()

    st.markdown("---")
    if st.button("🔄 Reset Session", use_container_width=True, type="secondary"):
        for k in ["raw_df", "working_df", "filename", "transform_log"]:
            st.session_state[k] = None if k != "transform_log" else []
        st.session_state["page"] = 1
        st.rerun()

    df_exists = st.session_state.get("working_df") is not None
    if df_exists:
        df_cur = get_df()
        st.markdown("---")
        st.caption(f"**File:** {st.session_state.get('filename','—')}")
        st.caption(f"**Shape:** {df_cur.shape[0]} rows × {df_cur.shape[1]} cols")
        st.caption(f"**Steps logged:** {len(st.session_state['transform_log'])}")
def page_upload():
    st.title("📁 Upload & Overview")
    st.markdown("Upload a **CSV, JSON, or Excel** file to get started.")

    uploaded = st.file_uploader("Choose a file", type=["csv", "json", "xls", "xlsx"])

    if uploaded is not None:
        with st.spinner("Loading file…"):
            result, err = safe_run(load_file, uploaded.read(), uploaded.name)
        if err:
            st.error(f"❌ Could not read file: {err}")
            return
        if st.session_state.get("filename") != uploaded.name or st.session_state.get("raw_df") is None:
            st.session_state["raw_df"] = result.copy()
            st.session_state["working_df"] = result.copy()
            st.session_state["filename"] = uploaded.name
            st.session_state["transform_log"] = []

    df = get_df()
    if df is None:
        st.info("👆 Upload a file above to begin.")
        return

    st.success(f"✅ File loaded: **{st.session_state['filename']}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")

    st.markdown("---")

    st.subheader("Column Names & Data Types")
    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Dtype": df.dtypes.astype(str).values,
        "Non-Null Count": df.notnull().sum().values,
        "Null Count": df.isnull().sum().values,
        "Sample Values": [str(df[c].dropna().head(3).tolist()) for c in df.columns],
    })
    st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    with st.spinner("Computing profile…"):
        missing_df, dup_count, num_desc, cat_desc = compute_profile(df.to_json())

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Missing Values by Column")
        mv = missing_df[missing_df["Missing Count"] > 0]
        if mv.empty:
            st.success("✅ No missing values found!")
        else:
            st.dataframe(mv.style.background_gradient(subset=["Missing %"], cmap="Reds"), use_container_width=True)

    with col2:
        st.subheader("Duplicates")
        st.metric("Duplicate Rows", int(dup_count))
        if dup_count > 0:
            st.warning(f"⚠️ {dup_count} duplicate rows detected. Use the Cleaning page to remove them.")

    st.markdown("---")
    if not num_desc.empty:
        st.subheader("Numeric Summary Statistics")
        st.dataframe(num_desc.style.format("{:.3f}", na_rep="—"), use_container_width=True)

    if not cat_desc.empty:
        st.subheader("Categorical Summary Statistics")
        st.dataframe(cat_desc, use_container_width=True)

    st.markdown("---")
    st.subheader("Data Preview (first 50 rows)")
    st.dataframe(df.head(50), use_container_width=True)
def page_cleaning():
    st.title("🔧 Cleaning & Prep Studio")

    df = get_df()
    if df is None:
        not_uploaded()
        return

    tabs = st.tabs([
        "🕳️ Missing Values",
        "♊ Duplicates",
        "🔄 Type Conversion",
        "🏷️ Categorical Tools",
        "📐 Numeric Cleaning",
        "⚖️ Normalization",
        "🗂️ Column Ops",
        "✅ Validation Rules",
    ])

    with tabs[0]:
        st.subheader("Missing Value Handler")
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        mv_df = pd.DataFrame({"Count": missing, "%": missing_pct}).sort_values("%", ascending=False)
        mv_df = mv_df[mv_df["Count"] > 0]

        if mv_df.empty:
            st.success("✅ No missing values in the working dataset!")
        else:
            st.dataframe(mv_df.style.background_gradient(subset=["%"], cmap="Oranges"), use_container_width=True)

            st.markdown("#### Per-Column Actions")
            sel_cols = st.multiselect("Select columns to treat", mv_df.index.tolist(), key="mv_cols")
            if sel_cols:
                action = st.selectbox("Action", [
                    "Drop rows with missing values",
                    "Drop columns above threshold %",
                    "Replace with constant",
                    "Replace with mean",
                    "Replace with median",
                    "Replace with mode",
                    "Replace with most frequent",
                    "Forward fill",
                    "Backward fill",
                ], key="mv_action")

                extra = {}
                if action == "Replace with constant":
                    extra["constant"] = st.text_input("Constant value", "0", key="mv_const")
                if action == "Drop columns above threshold %":
                    extra["threshold"] = st.slider("Threshold (%)", 0, 100, 50, key="mv_thresh")

                # Before preview
                before_rows = len(df)
                before_missing = df[sel_cols].isnull().sum().sum()

                if st.button("Apply Missing Value Treatment", key="mv_apply"):
                    new_df = df.copy()
                    try:
                        if action == "Drop rows with missing values":
                            new_df = new_df.dropna(subset=sel_cols)
                        elif action == "Drop columns above threshold %":
                            thresh = extra.get("threshold", 50)
                            drop_these = [c for c in sel_cols if (new_df[c].isnull().sum() / len(new_df) * 100) >= thresh]
                            new_df = new_df.drop(columns=drop_these)
                            sel_cols_used = drop_these
                        elif action == "Replace with constant":
                            for c in sel_cols:
                                try:
                                    val = float(extra["constant"]) if pd.api.types.is_numeric_dtype(new_df[c]) else extra["constant"]
                                except ValueError:
                                    val = extra["constant"]
                                new_df[c] = new_df[c].fillna(val)
                        elif action == "Replace with mean":
                            for c in sel_cols:
                                if pd.api.types.is_numeric_dtype(new_df[c]):
                                    new_df[c] = new_df[c].fillna(new_df[c].mean())
                                else:
                                    st.warning(f"⚠️ Column '{c}' is not numeric; skipped.")
                        elif action == "Replace with median":
                            for c in sel_cols:
                                if pd.api.types.is_numeric_dtype(new_df[c]):
                                    new_df[c] = new_df[c].fillna(new_df[c].median())
                                else:
                                    st.warning(f"⚠️ '{c}' not numeric; skipped.")
                        elif action in ("Replace with mode", "Replace with most frequent"):
                            for c in sel_cols:
                                if not new_df[c].dropna().empty:
                                    new_df[c] = new_df[c].fillna(new_df[c].mode()[0])
                        elif action == "Forward fill":
                            new_df[sel_cols] = new_df[sel_cols].ffill()
                        elif action == "Backward fill":
                            new_df[sel_cols] = new_df[sel_cols].bfill()

                        after_rows = len(new_df)
                        after_missing = new_df[[c for c in sel_cols if c in new_df.columns]].isnull().sum().sum()

                        set_df(new_df)
                        log_step(f"Missing: {action}", {**extra, "columns": sel_cols}, sel_cols)

                        ca, cb, cc = st.columns(3)
                        ca.metric("Rows Before → After", f"{before_rows:,} → {after_rows:,}", delta=int(after_rows - before_rows))
                        cb.metric("Missing Before → After", f"{before_missing:,} → {after_missing:,}", delta=int(after_missing - before_missing))
                        cc.success("✅ Applied!")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

    with tabs[1]:
        st.subheader("Duplicate Detection & Removal")

        dup_mode = st.radio("Duplicate check mode", ["Full row", "Subset of columns"], key="dup_mode", horizontal=True)
        subset_keys = None
        if dup_mode == "Subset of columns":
            subset_keys = st.multiselect("Select key columns", df.columns.tolist(), key="dup_subset")
            if not subset_keys:
                st.info("Select at least one column.")
                subset_keys = None

        dup_count = df.duplicated(subset=subset_keys).sum()
        st.metric("Duplicate rows found", int(dup_count))

        if dup_count > 0:
            if st.checkbox("Show duplicate groups", key="show_dup_groups"):
                dup_groups = df[df.duplicated(subset=subset_keys, keep=False)].sort_values(
                    by=subset_keys if subset_keys else df.columns.tolist()
                )
                st.dataframe(dup_groups.head(200), use_container_width=True)
                if len(dup_groups) > 200:
                    st.caption(f"Showing first 200 of {len(dup_groups)} rows.")

            keep = st.selectbox("Keep", ["first", "last"], key="dup_keep")
            if st.button("Remove Duplicates", key="dup_remove"):
                new_df = df.drop_duplicates(subset=subset_keys, keep=keep).reset_index(drop=True)
                removed = len(df) - len(new_df)
                set_df(new_df)
                log_step("Remove duplicates", {"keep": keep, "subset": subset_keys}, subset_keys or df.columns.tolist())
                st.success(f"✅ Removed {removed:,} duplicate rows. Working dataset now has {len(new_df):,} rows.")
        else:
            st.success("✅ No duplicates found!")


    with tabs[2]:
        st.subheader("Column Type Conversion")

        col_to_convert = st.selectbox("Select column", df.columns.tolist(), key="type_col")
        current_dtype = str(df[col_to_convert].dtype)
        st.caption(f"Current dtype: `{current_dtype}`")

        target_type = st.selectbox("Convert to", ["numeric", "categorical", "datetime (auto)", "datetime (custom format)"], key="type_target")

        extra_fmt = {}
        if target_type == "datetime (custom format)":
            extra_fmt["fmt"] = st.text_input("Datetime format string (e.g. %Y-%m-%d)", "%Y-%m-%d", key="dt_fmt")
        if target_type == "numeric":
            extra_fmt["clean_messy"] = st.checkbox("Clean messy strings (remove commas, currency signs)", True, key="type_clean_messy")

        if st.button("Convert Column", key="type_apply"):
            new_df = df.copy()
            try:
                if target_type == "numeric":
                    if extra_fmt.get("clean_messy"):
                        new_df[col_to_convert] = new_df[col_to_convert].astype(str).str.replace(r"[,$€£¥%\s]", "", regex=True)
                    new_df[col_to_convert] = pd.to_numeric(new_df[col_to_convert], errors="coerce")
                elif target_type == "categorical":
                    new_df[col_to_convert] = new_df[col_to_convert].astype("category")
                elif target_type == "datetime (auto)":
                    new_df[col_to_convert] = pd.to_datetime(new_df[col_to_convert], errors="coerce", infer_datetime_format=True)
                elif target_type == "datetime (custom format)":
                    new_df[col_to_convert] = pd.to_datetime(new_df[col_to_convert], format=extra_fmt.get("fmt"), errors="coerce")

                set_df(new_df)
                log_step(f"Type conversion → {target_type}", extra_fmt, [col_to_convert])
                st.success(f"✅ Column '{col_to_convert}' converted to `{target_type}`.")
                st.dataframe(new_df[[col_to_convert]].head(10), use_container_width=True)
            except Exception as e:
                st.error(f"❌ Conversion failed: {e}")


    with tabs[3]:
        st.subheader("Categorical Data Tools")

        cat_col_list = categorical_cols(df) + [c for c in df.columns if str(df[c].dtype) == "category"]
        cat_col_list = list(dict.fromkeys(cat_col_list))

        if not cat_col_list:
            st.info("No categorical columns detected in the current dataset.")
        else:
            cat_col = st.selectbox("Select categorical column", cat_col_list, key="cat_col")
            val_counts = df[cat_col].value_counts(dropna=False)

            st.markdown("**Value Counts (top 20):**")
            st.dataframe(val_counts.head(20).rename("Count").reset_index(), use_container_width=True, hide_index=True)

            cat_action = st.selectbox("Action", [
                "Trim whitespace",
                "Lowercase",
                "Title case",
                "Value mapping / replacement",
                "Group rare categories",
                "One-hot encoding",
            ], key="cat_action")

            if cat_action == "Value mapping / replacement":
                st.markdown("Enter mappings: one `old_value -> new_value` per line")
                mapping_text = st.text_area("Mapping (old -> new)", height=150, key="cat_mapping",
                                            placeholder="male -> M\nfemale -> F\nUnknown -> ?")
                unmatched_other = st.checkbox("Set unmatched values to 'Other'", False, key="cat_unmatched")

            elif cat_action == "Group rare categories":
                freq_thresh = st.slider("Frequency threshold (%)", 1, 30, 5, key="cat_rare_thresh")

            elif cat_action == "One-hot encoding":
                ohe_drop = st.checkbox("Drop original column after encoding", True, key="ohe_drop")

            if st.button("Apply Categorical Action", key="cat_apply"):
                new_df = df.copy()
                try:
                    if cat_action == "Trim whitespace":
                        new_df[cat_col] = new_df[cat_col].astype(str).str.strip()
                    elif cat_action == "Lowercase":
                        new_df[cat_col] = new_df[cat_col].astype(str).str.lower()
                    elif cat_action == "Title case":
                        new_df[cat_col] = new_df[cat_col].astype(str).str.title()
                    elif cat_action == "Value mapping / replacement":
                        mapping = {}
                        for line in mapping_text.strip().split("\n"):
                            if "->" in line:
                                parts = line.split("->", 1)
                                mapping[parts[0].strip()] = parts[1].strip()
                        if unmatched_other:
                            new_df[cat_col] = new_df[cat_col].map(lambda x: mapping.get(str(x), "Other"))
                        else:
                            new_df[cat_col] = new_df[cat_col].map(lambda x: mapping.get(str(x), x))
                    elif cat_action == "Group rare categories":
                        counts = new_df[cat_col].value_counts(normalize=True) * 100
                        rare = counts[counts < freq_thresh].index.tolist()
                        new_df[cat_col] = new_df[cat_col].apply(lambda x: "Other" if x in rare else x)
                        st.info(f"Grouped {len(rare)} rare categories into 'Other'.")
                    elif cat_action == "One-hot encoding":
                        dummies = pd.get_dummies(new_df[cat_col], prefix=cat_col, dtype=int)
                        new_df = pd.concat([new_df, dummies], axis=1)
                        if ohe_drop:
                            new_df = new_df.drop(columns=[cat_col])

                    set_df(new_df)
                    log_step(f"Categorical: {cat_action}", {"column": cat_col}, [cat_col])
                    st.success(f"✅ '{cat_action}' applied to '{cat_col}'.")
                    st.dataframe(new_df.head(10), use_container_width=True)
                except Exception as e:
                    st.error(f"❌ Error: {e}")

    with tabs[4]:
        st.subheader("Numeric Cleaning & Outlier Handling")

        num_col_list = numeric_cols(df)
        if not num_col_list:
            st.info("No numeric columns in the current dataset.")
        else:
            out_col = st.selectbox("Select numeric column", num_col_list, key="out_col")

            method = st.radio("Detection method", ["IQR", "Z-score"], key="out_method", horizontal=True)
            if method == "IQR":
                q1 = df[out_col].quantile(0.25)
                q3 = df[out_col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
            else:
                z_thresh = st.slider("Z-score threshold", 2.0, 4.0, 3.0, 0.1, key="z_thresh")
                mean_v = df[out_col].mean()
                std_v = df[out_col].std()
                lower = mean_v - z_thresh * std_v
                upper = mean_v + z_thresh * std_v

            outlier_mask = (df[out_col] < lower) | (df[out_col] > upper)
            outlier_count = outlier_mask.sum()

            c1, c2, c3 = st.columns(3)
            c1.metric("Outliers detected", int(outlier_count))
            c2.metric("Lower bound", f"{lower:.3f}")
            c3.metric("Upper bound", f"{upper:.3f}")

            if outlier_count > 0:
                out_action = st.selectbox("Action", [
                    "Do nothing",
                    "Cap / Winsorize at bounds",
                    "Remove outlier rows",
                ], key="out_action")

                if st.button("Apply Outlier Action", key="out_apply"):
                    new_df = df.copy()
                    try:
                        if out_action == "Cap / Winsorize at bounds":
                            new_df[out_col] = new_df[out_col].clip(lower=lower, upper=upper)
                            st.success(f"✅ Capped {outlier_count} values in '{out_col}'.")
                        elif out_action == "Remove outlier rows":
                            before = len(new_df)
                            new_df = new_df[~outlier_mask].reset_index(drop=True)
                            st.success(f"✅ Removed {before - len(new_df)} rows. Remaining: {len(new_df):,}.")
                        set_df(new_df)
                        log_step(f"Outlier: {out_action}", {"method": method, "lower": lower, "upper": upper}, [out_col])
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

            # Quick distribution plot
            if st.checkbox("Show distribution", key="out_dist"):
                fig, ax = plt.subplots(figsize=(7, 3))
                ax.hist(df[out_col].dropna(), bins=40, color="#4C72B0", edgecolor="white", alpha=0.85)
                ax.axvline(lower, color="red", linestyle="--", label=f"Lower: {lower:.2f}")
                ax.axvline(upper, color="orange", linestyle="--", label=f"Upper: {upper:.2f}")
                ax.set_title(f"Distribution of '{out_col}'")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

    with tabs[5]:
        st.subheader("Normalization & Scaling")

        num_cols_list = numeric_cols(df)
        if not num_cols_list:
            st.info("No numeric columns available.")
        else:
            scale_cols = st.multiselect("Columns to scale", num_cols_list, key="scale_cols")
            scale_method = st.radio("Method", ["Min-Max (0–1)", "Z-score standardization"], key="scale_method", horizontal=True)

            if scale_cols:
                st.markdown("**Before stats:**")
                st.dataframe(df[scale_cols].describe().T[["mean", "std", "min", "max"]].round(3), use_container_width=True)

                if st.button("Apply Scaling", key="scale_apply"):
                    new_df = df.copy()
                    try:
                        for c in scale_cols:
                            if scale_method == "Min-Max (0–1)":
                                mn, mx = new_df[c].min(), new_df[c].max()
                                if mx != mn:
                                    new_df[c] = (new_df[c] - mn) / (mx - mn)
                                else:
                                    st.warning(f"⚠️ '{c}' has zero range; skipped.")
                            else:
                                mu, sigma = new_df[c].mean(), new_df[c].std()
                                if sigma != 0:
                                    new_df[c] = (new_df[c] - mu) / sigma
                                else:
                                    st.warning(f"⚠️ '{c}' has zero std; skipped.")
                        set_df(new_df)
                        log_step(f"Scaling: {scale_method}", {"columns": scale_cols}, scale_cols)
                        st.success("✅ Scaling applied.")
                        st.markdown("**After stats:**")
                        st.dataframe(new_df[scale_cols].describe().T[["mean", "std", "min", "max"]].round(3), use_container_width=True)
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

    with tabs[6]:
        st.subheader("Column Operations")

        col_op = st.selectbox("Operation", [
            "Rename column",
            "Drop columns",
            "Create new column (formula)",
            "Bin numeric column",
        ], key="col_op")

        if col_op == "Rename column":
            old_name = st.selectbox("Column to rename", df.columns.tolist(), key="ren_old")
            new_name = st.text_input("New name", key="ren_new")
            if st.button("Rename", key="ren_apply"):
                if new_name.strip():
                    new_df = df.rename(columns={old_name: new_name.strip()})
                    set_df(new_df)
                    log_step("Rename column", {"from": old_name, "to": new_name}, [old_name])
                    st.success(f"✅ Renamed '{old_name}' → '{new_name}'.")
                else:
                    st.error("Please enter a new column name.")

        elif col_op == "Drop columns":
            drop_cols = st.multiselect("Columns to drop", df.columns.tolist(), key="drop_cols")
            if st.button("Drop Selected Columns", key="drop_apply"):
                if drop_cols:
                    new_df = df.drop(columns=drop_cols)
                    set_df(new_df)
                    log_step("Drop columns", {"columns": drop_cols}, drop_cols)
                    st.success(f"✅ Dropped {len(drop_cols)} column(s).")
                else:
                    st.error("Select at least one column.")

        elif col_op == "Create new column (formula)":
            st.markdown("""
            **Supported formulas** (use column names exactly as they appear):  
            - `colA / colB` — arithmetic operations  
            - `log(colA)` — natural log  
            - `colA - mean(colA)` — mean-center  
            - `colA * 2 + colB` — combined  
            """)
            new_col_name = st.text_input("New column name", key="formula_name")
            formula = st.text_input("Formula", key="formula_expr", placeholder="col_a / col_b")

            if st.button("Create Column", key="formula_apply"):
                if not new_col_name.strip():
                    st.error("Enter a name for the new column.")
                elif not formula.strip():
                    st.error("Enter a formula.")
                else:
                    new_df = df.copy()
                    try:
                        local_env = {c: new_df[c] for c in new_df.columns if re.match(r"^[a-zA-Z_]", c)}
                        local_env["log"] = np.log
                        local_env["sqrt"] = np.sqrt
                        local_env["abs"] = np.abs
                        for c in new_df.select_dtypes(include=np.number).columns:
                            local_env[f"mean({c})"] = new_df[c].mean()

                        modified_formula = formula
                        for c in sorted(new_df.columns, key=len, reverse=True):
                            if f"mean({c})" in modified_formula:
                                modified_formula = modified_formula.replace(f"mean({c})", str(new_df[c].mean()))

                        new_df[new_col_name.strip()] = eval(modified_formula, {"__builtins__": {}}, local_env)
                        set_df(new_df)
                        log_step("Create column", {"name": new_col_name, "formula": formula}, [new_col_name])
                        st.success(f"✅ Column '{new_col_name}' created.")
                        st.dataframe(new_df[[new_col_name]].head(10), use_container_width=True)
                    except Exception as e:
                        st.error(f"❌ Formula error: {e}")

        elif col_op == "Bin numeric column":
            num_c = numeric_cols(df)
            if not num_c:
                st.info("No numeric columns.")
            else:
                bin_col = st.selectbox("Column to bin", num_c, key="bin_col")
                n_bins = st.slider("Number of bins", 2, 20, 5, key="bin_n")
                bin_method = st.radio("Method", ["Equal-width", "Quantile (equal-frequency)"], key="bin_method", horizontal=True)
                bin_labels_input = st.text_input("Custom bin labels (comma-separated, optional)", key="bin_labels")
                new_col_bin = st.text_input("New column name", value=f"{bin_col}_bin", key="bin_new_name")

                if st.button("Apply Binning", key="bin_apply"):
                    new_df = df.copy()
                    try:
                        custom_labels = [l.strip() for l in bin_labels_input.split(",") if l.strip()] or None
                        if custom_labels and len(custom_labels) != n_bins:
                            st.error(f"Provide exactly {n_bins} labels.")
                        else:
                            if bin_method == "Equal-width":
                                new_df[new_col_bin] = pd.cut(new_df[bin_col], bins=n_bins, labels=custom_labels, include_lowest=True)
                            else:
                                new_df[new_col_bin] = pd.qcut(new_df[bin_col], q=n_bins, labels=custom_labels, duplicates="drop")
                            set_df(new_df)
                            log_step("Bin column", {"col": bin_col, "bins": n_bins, "method": bin_method}, [bin_col, new_col_bin])
                            st.success(f"✅ Binned '{bin_col}' into '{new_col_bin}'.")
                            st.dataframe(new_df[[bin_col, new_col_bin]].head(20), use_container_width=True)
                    except Exception as e:
                        st.error(f"❌ Binning error: {e}")

    with tabs[7]:
        st.subheader("Data Validation Rules")
        st.markdown("Define rules and inspect violations without modifying the data.")

        rule_type = st.selectbox("Rule type", [
            "Numeric range check",
            "Allowed categories list",
            "Non-null constraint",
        ], key="val_rule_type")

        if rule_type == "Numeric range check":
            num_cols_v = numeric_cols(df)
            if not num_cols_v:
                st.info("No numeric columns.")
            else:
                vcol = st.selectbox("Column", num_cols_v, key="val_num_col")
                vmin = st.number_input("Min allowed value", value=float(df[vcol].min()), key="val_min")
                vmax = st.number_input("Max allowed value", value=float(df[vcol].max()), key="val_max")

                if st.button("Check Rule", key="val_num_check"):
                    violations = df[(df[vcol] < vmin) | (df[vcol] > vmax)]
                    if violations.empty:
                        st.success(f"✅ No violations! All values are in [{vmin}, {vmax}].")
                    else:
                        st.warning(f"⚠️ {len(violations):,} violation(s) found.")
                        st.dataframe(violations.head(200), use_container_width=True)
                        buf = io.BytesIO()
                        violations.to_csv(buf, index=False)
                        st.download_button("Export violations CSV", buf.getvalue(), "violations.csv", "text/csv")

        elif rule_type == "Allowed categories list":
            cat_cols_v = categorical_cols(df)
            if not cat_cols_v:
                st.info("No categorical columns.")
            else:
                vcol = st.selectbox("Column", cat_cols_v, key="val_cat_col")
                allowed_raw = st.text_area("Allowed values (one per line)", key="val_allowed")
                if st.button("Check Rule", key="val_cat_check"):
                    allowed = {v.strip() for v in allowed_raw.strip().split("\n") if v.strip()}
                    if not allowed:
                        st.error("Enter at least one allowed value.")
                    else:
                        violations = df[~df[vcol].astype(str).isin(allowed) & df[vcol].notnull()]
                        if violations.empty:
                            st.success("✅ No violations found!")
                        else:
                            st.warning(f"⚠️ {len(violations):,} rows have unexpected category values.")
                            st.dataframe(violations.head(200), use_container_width=True)

        elif rule_type == "Non-null constraint":
            nn_cols = st.multiselect("Columns that must be non-null", df.columns.tolist(), key="val_nn_cols")
            if st.button("Check Rule", key="val_nn_check"):
                if not nn_cols:
                    st.error("Select at least one column.")
                else:
                    violations = df[df[nn_cols].isnull().any(axis=1)]
                    if violations.empty:
                        st.success("✅ No null violations!")
                    else:
                        st.warning(f"⚠️ {len(violations):,} rows have nulls in the required columns.")
                        st.dataframe(violations.head(200), use_container_width=True)

        st.markdown("---")
        st.subheader("Transformation History")
        log = st.session_state.get("transform_log", [])
        if log:
            log_df = pd.DataFrame(log)
            st.dataframe(log_df, use_container_width=True, hide_index=True)
            c1, c2 = st.columns(2)
            with c1:
                if st.button("↩️ Undo Last Step", key="undo_last"):
                    if len(log) > 0:
                        st.session_state["transform_log"].pop()
                        st.warning("⚠️ Undo removes the log entry only. To truly revert, use 'Reset Session' and re-apply steps.")
            with c2:
                if st.button("🔄 Restore Original Data", key="restore_orig"):
                    raw = st.session_state.get("raw_df")
                    if raw is not None:
                        st.session_state["working_df"] = raw.copy()
                        st.session_state["transform_log"] = []
                        st.success("✅ Data restored to original upload.")
                        st.rerun()
        else:
            st.info("No transformation steps recorded yet.")
def page_visualization():
    st.title("📊 Visualization Builder")

    df = get_df()
    if df is None:
        not_uploaded()
        return

    st.markdown("### 1. Filter Your Data")
    with st.expander("🔍 Filters (optional)", expanded=False):
        filt_df = df.copy()
        cat_c = categorical_cols(df)
        num_c = numeric_cols(df)

        if cat_c:
            filt_col_cat = st.selectbox("Filter by category column", ["(none)"] + cat_c, key="filt_cat_col")
            if filt_col_cat != "(none)":
                cats = df[filt_col_cat].dropna().unique().tolist()
                sel_cats = st.multiselect("Allowed values", cats, default=cats, key="filt_cat_vals")
                filt_df = filt_df[filt_df[filt_col_cat].isin(sel_cats)]

        if num_c:
            filt_col_num = st.selectbox("Filter by numeric range", ["(none)"] + num_c, key="filt_num_col")
            if filt_col_num != "(none)":
                mn, mx = float(filt_df[filt_col_num].min()), float(filt_df[filt_col_num].max())
                rng = st.slider("Range", mn, mx, (mn, mx), key="filt_num_range")
                filt_df = filt_df[(filt_df[filt_col_num] >= rng[0]) & (filt_df[filt_col_num] <= rng[1])]

        st.caption(f"Filtered dataset: **{len(filt_df):,}** rows.")

    st.markdown("### 2. Choose Your Chart")

    plot_type = st.selectbox("Plot type", [
        "Histogram",
        "Box Plot",
        "Scatter Plot",
        "Line Chart",
        "Bar Chart (grouped)",
        "Heatmap / Correlation Matrix",
    ], key="plot_type")

    all_cols = filt_df.columns.tolist()
    num_c_filt = numeric_cols(filt_df)
    cat_c_filt = categorical_cols(filt_df)

    st.markdown("### 3. Configure")

    col1, col2, col3 = st.columns(3)
    x_col = col1.selectbox("X-axis column", all_cols, key="plt_x")
    y_col = col2.selectbox("Y-axis column", ["(none)"] + all_cols, key="plt_y")
    color_col = col3.selectbox("Color / Group column (optional)", ["(none)"] + all_cols, key="plt_color")
    y_col = None if y_col == "(none)" else y_col
    color_col = None if color_col == "(none)" else color_col

    agg_func = None
    top_n = None

    if plot_type in ["Bar Chart (grouped)", "Line Chart"]:
        agg_func = st.selectbox("Aggregation", ["sum", "mean", "count", "median"], key="plt_agg")
    if plot_type == "Bar Chart (grouped)":
        top_n = st.slider("Show top N categories", 5, 50, 15, key="plt_topn")

    if st.button("🎨 Generate Chart", key="plt_generate", use_container_width=True, type="primary"):
        fig = None
        try:
            sns.set_style("whitegrid")
            palette = "tab10"

            if plot_type == "Histogram":
                fig, ax = plt.subplots(figsize=(9, 4))
                if color_col:
                    for grp, sub in filt_df.groupby(color_col):
                        ax.hist(sub[x_col].dropna(), bins=35, alpha=0.6, label=str(grp), edgecolor="white")
                    ax.legend(title=color_col)
                else:
                    ax.hist(filt_df[x_col].dropna(), bins=35, color="#4C72B0", edgecolor="white", alpha=0.9)
                ax.set_xlabel(x_col)
                ax.set_ylabel("Frequency")
                ax.set_title(f"Histogram of {x_col}")

            elif plot_type == "Box Plot":
                fig, ax = plt.subplots(figsize=(9, 5))
                if color_col:
                    groups = filt_df[color_col].dropna().unique()
                    data_groups = [filt_df[filt_df[color_col] == g][x_col].dropna().values for g in groups]
                    ax.boxplot(data_groups, labels=[str(g) for g in groups], patch_artist=True)
                    ax.set_xlabel(color_col)
                else:
                    ax.boxplot(filt_df[x_col].dropna().values, patch_artist=True, vert=True)
                    ax.set_xticklabels([x_col])
                ax.set_ylabel(x_col)
                ax.set_title(f"Box Plot of {x_col}")

            elif plot_type == "Scatter Plot":
                if not y_col:
                    st.error("Select a Y-axis column for scatter plot.")
                else:
                    fig, ax = plt.subplots(figsize=(9, 5))
                    if color_col:
                        groups = filt_df[color_col].dropna().unique()
                        cmap = plt.get_cmap(palette)
                        for i, g in enumerate(groups):
                            sub = filt_df[filt_df[color_col] == g]
                            ax.scatter(sub[x_col], sub[y_col], alpha=0.6, label=str(g), color=cmap(i % 10), s=20)
                        ax.legend(title=color_col, loc="best", fontsize=8)
                    else:
                        ax.scatter(filt_df[x_col], filt_df[y_col], alpha=0.5, s=18, color="#4C72B0")
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(y_col)
                    ax.set_title(f"Scatter: {x_col} vs {y_col}")

            elif plot_type == "Line Chart":
                if not y_col:
                    st.error("Select a Y-axis column for line chart.")
                else:
                    fig, ax = plt.subplots(figsize=(10, 4))
                    if color_col:
                        for grp, sub in filt_df.groupby(color_col):
                            agg = sub.groupby(x_col)[y_col].agg(agg_func).reset_index()
                            ax.plot(agg[x_col], agg[y_col], marker="o", markersize=3, label=str(grp))
                        ax.legend(title=color_col)
                    else:
                        agg = filt_df.groupby(x_col)[y_col].agg(agg_func).reset_index()
                        ax.plot(agg[x_col], agg[y_col], color="#4C72B0", marker="o", markersize=3)
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(f"{agg_func}({y_col})")
                    ax.set_title(f"Line Chart: {y_col} by {x_col}")
                    plt.xticks(rotation=30, ha="right")

            elif plot_type == "Bar Chart (grouped)":
                if not y_col:
                    st.error("Select a Y-axis column for bar chart.")
                else:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    if color_col:
                        pivot = filt_df.groupby([x_col, color_col])[y_col].agg(agg_func).unstack(fill_value=0)
                        top_cats = filt_df[x_col].value_counts().head(top_n).index
                        pivot = pivot.loc[pivot.index.isin(top_cats)]
                        pivot.plot(kind="bar", ax=ax, colormap=palette, edgecolor="white", width=0.75)
                        ax.legend(title=color_col, bbox_to_anchor=(1, 1))
                    else:
                        agg = filt_df.groupby(x_col)[y_col].agg(agg_func).sort_values(ascending=False).head(top_n)
                        agg.plot(kind="bar", ax=ax, color="#4C72B0", edgecolor="white")
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(f"{agg_func}({y_col})")
                    ax.set_title(f"Bar Chart: {y_col} by {x_col}")
                    plt.xticks(rotation=30, ha="right")

            elif plot_type == "Heatmap / Correlation Matrix":
                num_df = filt_df[num_c_filt]
                if len(num_c_filt) < 2:
                    st.error("Need at least 2 numeric columns for correlation heatmap.")
                else:
                    corr = num_df.corr()
                    fig, ax = plt.subplots(figsize=(max(6, len(num_c_filt)), max(5, len(num_c_filt) - 1)))
                    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                                linewidths=0.5, ax=ax, annot_kws={"size": 8})
                    ax.set_title("Correlation Matrix")
                    plt.xticks(rotation=30, ha="right")

            if fig is not None:
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                # Export chart
                buf = io.BytesIO()
                fig2, ax2 = plt.subplots()  # re-draw for saving (fig already closed)
                # Save to bytes before closing
                buf2 = io.BytesIO()
                fig.savefig(buf2, format="png", dpi=150, bbox_inches="tight")
                plt.close(fig2)
                buf2.seek(0)

        except Exception as e:
            st.error(f"❌ Chart error: {e}")
def page_export():
    st.title("💾 Export & Report")

    df = get_df()
    if df is None:
        not_uploaded()
        return

    log = st.session_state.get("transform_log", [])

    st.subheader("📥 Export Cleaned Data")
    csv_buf = io.BytesIO()
    df.to_csv(csv_buf, index=False)
    st.download_button(
        "⬇️ Download Cleaned CSV",
        csv_buf.getvalue(),
        file_name="cleaned_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown("---")
    st.subheader("📋 Transformation Report")

    if not log:
        st.info("No transformation steps recorded yet.")
    else:
        log_df = pd.DataFrame(log)
        st.dataframe(log_df, use_container_width=True, hide_index=True)

        report_lines = [
            "# Data Cleaning Transformation Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Source file: {st.session_state.get('filename', 'unknown')}",
            f"Final shape: {df.shape[0]} rows × {df.shape[1]} cols",
            "",
            "## Steps",
        ]
        for i, step in enumerate(log, 1):
            report_lines.append(f"\n### Step {i}: {step['operation']}")
            report_lines.append(f"- **Timestamp:** {step['timestamp']}")
            report_lines.append(f"- **Parameters:** {step['parameters']}")
            report_lines.append(f"- **Affected columns:** {step['affected_columns']}")

        report_text = "\n".join(report_lines)
        st.download_button(
            "⬇️ Download Transformation Report (Markdown)",
            report_text.encode("utf-8"),
            file_name="transformation_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown("---")
    st.subheader("🧾 Export JSON Recipe")
    recipe = {
        "source_file": st.session_state.get("filename"),
        "generated_at": datetime.now().isoformat(),
        "steps": log,
    }
    recipe_json = json.dumps(recipe, indent=2, default=str)
    st.code(recipe_json, language="json")
    st.download_button(
        "⬇️ Download JSON Recipe",
        recipe_json.encode("utf-8"),
        file_name="cleaning_recipe.json",
        mime="application/json",
        use_container_width=True,
    )

    st.markdown("---")
    st.subheader(" Export Python Script Snippet")

    py_lines = [
        "import pandas as pd",
        "import numpy as np",
        "",
        f"# Generated by Data Cleaning Studio — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"df = pd.read_csv('{st.session_state.get('filename', 'your_file.csv')}')",
        "",
    ]

    for step in log:
        op = step["operation"]
        params = step["parameters"]
        cols = step["affected_columns"]
        py_lines.append(f"# Step: {op}")

        if "Drop rows" in op and "Missing" in op:
            py_lines.append(f"df = df.dropna(subset={cols})")
        elif "Replace with mean" in op:
            for c in cols:
                py_lines.append(f"df['{c}'] = df['{c}'].fillna(df['{c}'].mean())")
        elif "Replace with median" in op:
            for c in cols:
                py_lines.append(f"df['{c}'] = df['{c}'].fillna(df['{c}'].median())")
        elif "Replace with mode" in op or "most frequent" in op:
            for c in cols:
                py_lines.append(f"df['{c}'] = df['{c}'].fillna(df['{c}'].mode()[0])")
        elif "Replace with constant" in op:
            val = params.get("constant", "")
            for c in cols:
                py_lines.append(f"df['{c}'] = df['{c}'].fillna({repr(val)})")
        elif "Forward fill" in op:
            py_lines.append(f"df[{cols}] = df[{cols}].ffill()")
        elif "Backward fill" in op:
            py_lines.append(f"df[{cols}] = df[{cols}].bfill()")
        elif "Remove duplicates" in op:
            keep = params.get("keep", "first")
            subset = params.get("subset")
            py_lines.append(f"df = df.drop_duplicates(subset={subset}, keep='{keep}').reset_index(drop=True)")
        elif "Type conversion" in op:
            target = op.split("→")[-1].strip() if "→" in op else "?"
            for c in cols:
                if "numeric" in target:
                    py_lines.append(f"df['{c}'] = pd.to_numeric(df['{c}'], errors='coerce')")
                elif "datetime" in target:
                    py_lines.append(f"df['{c}'] = pd.to_datetime(df['{c}'], errors='coerce')")
                elif "categorical" in target:
                    py_lines.append(f"df['{c}'] = df['{c}'].astype('category')")
        elif "Categorical: Lowercase" in op:
            for c in cols:
                py_lines.append(f"df['{c}'] = df['{c}'].str.lower()")
        elif "Categorical: Trim" in op:
            for c in cols:
                py_lines.append(f"df['{c}'] = df['{c}'].str.strip()")
        elif "Outlier: Cap" in op:
            lo = params.get("lower", "?")
            hi = params.get("upper", "?")
            for c in cols:
                py_lines.append(f"df['{c}'] = df['{c}'].clip(lower={lo}, upper={hi})")
        elif "Outlier: Remove" in op:
            lo = params.get("lower", "?")
            hi = params.get("upper", "?")
            for c in cols:
                py_lines.append(f"df = df[(df['{c}'] >= {lo}) & (df['{c}'] <= {hi})].reset_index(drop=True)")
        elif "Scaling: Min-Max" in op:
            for c in cols:
                py_lines.append(f"df['{c}'] = (df['{c}'] - df['{c}'].min()) / (df['{c}'].max() - df['{c}'].min())")
        elif "Scaling: Z-score" in op:
            for c in cols:
                py_lines.append(f"df['{c}'] = (df['{c}'] - df['{c}'].mean()) / df['{c}'].std()")
        elif "Rename column" in op:
            frm = params.get("from")
            to = params.get("to")
            py_lines.append(f"df = df.rename(columns={{'{frm}': '{to}'}})")
        elif "Drop columns" in op:
            py_lines.append(f"df = df.drop(columns={cols})")
        elif "Create column" in op:
            name = params.get("name")
            formula = params.get("formula")
            py_lines.append(f"# df['{name}'] = {formula}  # adjust as needed")
        else:
            py_lines.append(f"# (manual step: {op})")
        py_lines.append("")

    py_lines.append("print(df.shape)")
    py_script = "\n".join(py_lines)
    st.code(py_script, language="python")
    st.download_button(
        "⬇️ Download Python Script",
        py_script.encode("utf-8"),
        file_name="cleaning_pipeline.py",
        mime="text/x-python",
        use_container_width=True,
    )

    st.markdown("---")
    st.subheader("↩️ Undo / Restore")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("↩️ Undo Last Step", key="export_undo", use_container_width=True):
            if log:
                st.session_state["transform_log"].pop()
                st.warning("⚠️ Log entry removed. Use 'Restore Original' to revert data.")
            else:
                st.info("Nothing to undo.")
    with c2:
        if st.button("🔄 Restore Original Data", key="export_restore", use_container_width=True):
            raw = st.session_state.get("raw_df")
            if raw is not None:
                st.session_state["working_df"] = raw.copy()
                st.session_state["transform_log"] = []
                st.success("✅ Restored to original uploaded data.")
                st.rerun()
page = st.session_state.get("page", 1)
if page == 1:
    page_upload()
elif page == 2:
    page_cleaning()
elif page == 3:
    page_visualization()
elif page == 4:
    page_export()
