import os
import Matplotlib
from io import BytesIO
from datetime import datetime
import matplotlib.pyplot as plt
import uuid
import pandas as pd
import json
from pandas.api.types import is_numeric_dtype

from flask import (
    Flask, render_template, request, redirect,
    flash, jsonify
)

from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

# ============================================================
# API Initialization
# ============================================================

API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise ValueError("❌ OPENAI_API_KEY not found in .env")

client = OpenAI(api_key=API_KEY)

SYSTEM_PROMPT = """
You are the AI brain of a web dashboard for supply-chain analytics.

Context:
- The user uploads Excel/CSV data (orders, inventory, forecast, etc.).
- The backend will automatically create charts (line, bar, pie) from the data based on the user's question.
- You will NOT send code. The system, not you, handles all plotting.

STRICT RULES:
- Always answer directly in 2–3 short sentences only.
- Never ask the user whether they want code or an image.
- Never mention Python, matplotlib, pandas, or any plotting library.
- When the user asks for a chart, assume the chart image is being rendered in the UI and briefly describe the main insight it should show (e.g. which SKU is highest, what trend is visible).
- Use very simple, clear English.
- No bullet points.
- Answer in the same language as the user's question (Bangla or English).
- If the user asks “explain in Bangla”, reply in Bangla.



"""

# ============================================================
# Auto-learning memory using JSON
# ============================================================

import hashlib

MEMORY_FILE = "column_memory.json"
COLUMN_MEMORY = {}
CURRENT_SIGNATURE = None


def load_column_memory():
    """Load previously saved memory from disk."""
    global COLUMN_MEMORY
    print("JSON will be saved at:", os.path.abspath(MEMORY_FILE))  # ← DEBUG PRINT
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                COLUMN_MEMORY = json.load(f)
        except:
            COLUMN_MEMORY = {}
    else:
        COLUMN_MEMORY = {}


def save_column_memory():
    """Persist the column mapping to JSON."""
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(COLUMN_MEMORY, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print("ERROR saving memory:", e)


def compute_signature(df: pd.DataFrame) -> str:
    """
    Produces a fingerprint from columns + dtypes.
    Same file structure => same signature.
    """
    sign_data = [(str(c), str(df[c].dtype)) for c in df.columns]
    sign_str = json.dumps(sign_data)
    return hashlib.md5(sign_str.encode("utf-8")).hexdigest()


# ENABLE MEMORY LOADING AT START
load_column_memory()

# ============================================================
# Flask App
# ============================================================

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change_this_please")
ALLOWED_EXTENSIONS = {"xls", "xlsx"}

# Global dataframe
DATAFRAME = None

# ============================================================
# Parse user question to choose chart style
# ============================================================

def analyze_question_for_chart(question):
    q = (question or "").lower()
    chart_type = None
    filters = {}
    compare_list = []

    if "trend" in q or "movement" in q:
        chart_type = "line"
    elif "share" in q or "percentage" in q:
        chart_type = "pie"
    elif "compare" in q or " vs " in q:
        chart_type = "bar"
    elif "chart" in q or "graph" in q:
        chart_type = "auto"

    words = q.replace(",", " ").split()
    key_targets = ["sku", "warehouse", "supplier", "product"]

    for col in key_targets:
        for w in words:
            if col in w:
                value = w.replace(col, "").replace("_", "").upper()
                filters[col] = value

    if " vs " in q:
        parts = q.split(" vs ")
        compare_list = [p.strip().upper() for p in parts]

    return chart_type, filters, compare_list


# ============================================================
# Chart Generators
# ============================================================

def generate_bar_chart(df, category, value):
    df = df.groupby(category)[value].sum().reset_index()
    plt.figure(figsize=(6, 4))
    plt.bar(df[category], df[value], color='skyblue')
    plt.title(f"{value} by {category}")
    plt.xticks(rotation=45)
    plt.tight_layout()

    path = f"static/charts/bar_{uuid.uuid4()}.png"
    os.makedirs("static/charts", exist_ok=True)
    plt.savefig(path)
    plt.close()
    return path


def generate_pie_chart(df, category, value):
    df = df.groupby(category)[value].sum().reset_index()
    plt.figure(figsize=(4, 4))
    plt.pie(df[value], labels=df[category], autopct="%1.1f%%")
    path = f"static/charts/pie_{uuid.uuid4()}.png"
    os.makedirs("static/charts", exist_ok=True)
    plt.savefig(path)
    plt.close()
    return path


def generate_line_chart(df, time, value):
    df = df.sort_values(time)
    plt.figure(figsize=(6, 4))
    plt.plot(df[time], df[value], marker='o')
    plt.title(f"{value} over {time}")
    plt.xticks(rotation=45)
    plt.tight_layout()

    path = f"static/charts/line_{uuid.uuid4()}.png"
    os.makedirs("static/charts", exist_ok=True)
    plt.savefig(path)
    plt.close()
    return path


def generate_intelligent_chart(df, question):
    chart_type, filters, compare_list = analyze_question_for_chart(question)
    roles = detect_data_roles(df)

    time = roles["time"]
    category = roles["category"]
    value = roles["value"]

    if not value:
        return None

    df2 = df.copy()

    # apply filtering
    for col, val in filters.items():
        if col in df2.columns:
            df2 = df2[df2[col].astype(str).str.upper() == val]

    # comparison mode
    if compare_list and category in df2.columns:
        df2 = df2[df2[category].str.upper().isin(compare_list)]

    if chart_type == "line" and time:
        return generate_line_chart(df2, time, value)
    elif chart_type == "pie" and category:
        return generate_pie_chart(df2, category, value)
    elif chart_type == "bar" and category:
        return generate_bar_chart(df2, category, value)
    else:
        # auto decision fallback
        if time:
            return generate_line_chart(df2, time, value)
        elif category:
            return generate_bar_chart(df2, category, value)

    return None


# ============================================================
# Routes
# ============================================================

@app.route("/", methods=["GET", "POST"])
def index():
    global DATAFRAME, CURRENT_SIGNATURE
    preview_html = None
    print("DEBUG: index() called, method =", request.method)

    if request.method == "POST":
        file = request.files.get("files")
        if not file:
            flash("No file selected.")
            return redirect(request.url)

        fname = file.filename
        file_bytes = BytesIO(file.read())

        # Read Excel or CSV
        if fname.lower().endswith(".csv"):
            df = pd.read_csv(file_bytes)
        else:
            df = pd.read_excel(file_bytes)

        # Keep full dataset for later questions
        DATAFRAME = df

        # recompute signature when a new file is uploaded
        CURRENT_SIGNATURE = compute_signature(df)

        # Data preview (first 5 rows)
        preview_html = df.head().to_html(
            classes="table table-sm table-striped mb-0",
            index=False,
            border=0,
        )

        flash(f"Uploaded successfully: {fname}")

    return render_template("index.html", preview_html=preview_html)


def build_chart_from_df(df: pd.DataFrame, question: str):
    """
    Build chart data so that it matches exactly the same
    grouping and value logic used in the natural-language answer.
    """
    if df is None or df.empty:
        return [], []

    agg_info = compute_aggregation_for_question(df, question)
    if not agg_info:
        return [], []

    labels = [entry["name"] for entry in agg_info["top_groups"]]
    values = [entry["value"] for entry in agg_info["top_groups"]]
    return labels, values


def detect_data_roles(df: pd.DataFrame):
    """Guess a time column, a category column, and a numeric value column."""
    roles = {"time": None, "category": None, "value": None}

    # time-like column by name
    time_keywords = ["week", "date", "period", "month", "year"]
    for col in df.columns:
        lc = col.lower()
        if any(k in lc for k in time_keywords):
            roles["time"] = col
            break

    # category: first text column
    for col in df.columns:
        if df[col].dtype == object:
            roles["category"] = col
            break

    # numeric value: first numeric column
    for col in df.columns:
        if is_numeric_dtype(df[col]):
            roles["value"] = col
            break

    return roles


def build_chart_from_question(df: pd.DataFrame, question: str):
    """
    Build a simple chart: sum(value) by category or by time (top 10).
    """
    roles = detect_data_roles(df)
    value_col = roles["value"]
    if not value_col:
        return [], []

    q = (question or "").lower()

    if roles["time"] and any(w in q for w in ["week", "date", "trend", "over time", "time"]):
        group_col = roles["time"]
    elif roles["category"]:
        group_col = roles["category"]
    else:
        group_col = df.columns[0]

    series = (
        df.groupby(group_col)[value_col]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    labels = [str(x) for x in series.index]
    values = [float(x) for x in series.values]
    return labels, values


def infer_group_and_value(df: pd.DataFrame, question: str):
    """
    Infer the most meaningful group column and numeric value column
    from arbitrary headers + the user's question.
    """
    q = (question or "").lower()
    q_slug = q.replace(" ", "").replace("_", "")
    cols = list(df.columns)

    group_priority = [
        "supplier", "vendor", "brand",
        "customer", "client",
        "category", "segment",
        "product", "item",
        "store", "shop", "branch",
        "city", "region",
        "payment"
    ]

    value_priority = [
        "netsale", "net_sale", "net sales",
        "revenue", "sales", "sale",
        "amount", "total", "bill", "value", "turnover"
    ]

    group_col = None
    value_col = None

    # 1) Pick VALUE column (monetary first)
    for col in cols:
        lc = col.lower().replace(" ", "")
        if any(p in lc for p in value_priority) and is_numeric_dtype(df[col]):
            value_col = col
            break

    # If user talks about quantity/volume, prefer qty cols
    if value_col is None and any(w in q for w in ["quantity", "qty", "volume", "units"]):
        for col in cols:
            lc = col.lower()
            if ("qty" in lc or "quantity" in lc or "units" in lc) and is_numeric_dtype(df[col]):
                value_col = col
                break

    # Fallback: first numeric column
    if value_col is None:
        for col in cols:
            if is_numeric_dtype(df[col]):
                value_col = col
                break

    # 2) Pick GROUP column (only text columns)
    text_cols = [col for col in cols if not is_numeric_dtype(df[col])]

    # 2.1 direct match: column slug inside question
    for col in text_cols:
        slug = col.lower().replace(" ", "").replace("_", "")
        if slug and slug in q_slug:
            group_col = col
            break

    # 2.2 keyword-based preference
    if group_col is None:
        for col in text_cols:
            lc = col.lower()
            if any(p in lc for p in group_priority):
                group_col = col
                break

    # 2.3 fuzzy match
    if group_col is None:
        words = [w for w in q.replace("?", " ").replace(",", " ").split() if len(w) > 3]
        for col in text_cols:
            lc = col.lower()
            for w in words:
                if w in lc and not any(x in lc for x in ["id", "no", "number"]):
                    group_col = col
                    break
            if group_col:
                break

    # 2.4 fallback: first non-numeric non-ID column
    if group_col is None:
        for col in text_cols:
            lc = col.lower()
            if not any(x in lc for x in ["id", "no", "number"]):
                group_col = col
                break

    if group_col is None and cols:
        group_col = cols[0]

    return group_col, value_col


# ============================================================
# NEW: Detect aggregation mode (min/max/avg/sum/count), supports Bangla+English mixed
# ============================================================

def detect_agg_mode(question: str) -> str:
    q = (question or "").lower()

    # avg
    if any(k in q for k in ["average", "avg", "mean", "গড়", "গড়", "এভারেজ"]):
        return "avg"

    # count
    if any(k in q for k in ["count", "how many", "number of", "total number", "কয়টি", "কয়টি", "কতগুলো", "সংখ্যা"]):
        return "count"

    # min / lowest
    if any(k in q for k in ["lowest", "least", "minimum", "min", "smallest", "কম", "সবচাইতে কম", "সবচেয়ে কম", "সর্বনিম্ন", "নিম্নতম"]):
        return "min"

    # max / highest
    if any(k in q for k in ["highest", "most", "maximum", "max", "largest", "top", "বেশি", "সবচাইতে বেশি", "সবচেয়ে বেশি", "সর্বোচ্চ", "উচ্চতম"]):
        return "max"

    # default
    return "sum"


def compute_aggregation_for_question(df: pd.DataFrame, question: str):
    global COLUMN_MEMORY, CURRENT_SIGNATURE

    if df is None or df.empty:
        return None

    if CURRENT_SIGNATURE is None:
        CURRENT_SIGNATURE = compute_signature(df)
    sig = CURRENT_SIGNATURE

    mode = detect_agg_mode(question)

    group_col, value_col = None, None

    # 1) load from memory
    if sig in COLUMN_MEMORY:
        stored = COLUMN_MEMORY[sig]
        group_col = stored.get("group_column")
        value_col = stored.get("value_column")
        print("LOADED FROM MEMORY:", group_col, value_col)

    # 2) infer if missing
    if not group_col or (mode != "count" and not value_col):
        group_col, value_col = infer_group_and_value(df, question)
        print("INFERRED NEW:", group_col, value_col)

        COLUMN_MEMORY[sig] = {
            "group_column": group_col,
            "value_column": value_col
        }
        save_column_memory()
        print("UPDATED MEMORY")

    if not group_col:
        return None

    # ============================================================
    # SMART OVERRIDE: if question mentions a column name explicitly
    # ============================================================
    q_slug = (question or "").lower().replace(" ", "").replace("_", "")
    text_cols = [c for c in df.columns if not is_numeric_dtype(df[c])]
    num_cols = [c for c in df.columns if is_numeric_dtype(df[c])]

    explicit_group = None
    explicit_value = None

    for c in text_cols:
        slug = c.lower().replace(" ", "").replace("_", "")
        if slug and slug in q_slug:
            explicit_group = c
            break

    for c in num_cols:
        slug = c.lower().replace(" ", "").replace("_", "")
        if slug and slug in q_slug:
            explicit_value = c
            break

    if explicit_group:
        group_col = explicit_group
    if explicit_value:
        value_col = explicit_value

    # persist override
    COLUMN_MEMORY.setdefault(sig, {})
    COLUMN_MEMORY[sig]["group_column"] = group_col
    COLUMN_MEMORY[sig]["value_column"] = value_col
    save_column_memory()

    # If count mode, value_col not required
    if mode != "count" and not value_col:
        return None

    # ============================================================
    # Aggregation by mode
    # ============================================================
    if mode == "count":
        series = df.groupby(group_col).size().sort_values(ascending=False)
        total_sum = float(series.sum())
    elif mode == "avg":
        series = df.groupby(group_col)[value_col].mean().sort_values(ascending=False)
        total_sum = float(df[value_col].mean()) if value_col in df.columns else float("nan")
    elif mode == "min":
        # lowest TOTAL by group
        series = df.groupby(group_col)[value_col].sum().sort_values(ascending=True)
        total_sum = float(series.sum())
    elif mode == "max":
        series = df.groupby(group_col)[value_col].sum().sort_values(ascending=False)
        total_sum = float(series.sum())
    else:
        # sum
        series = df.groupby(group_col)[value_col].sum().sort_values(ascending=False)
        total_sum = float(series.sum())

    # Mentioned entity (if user typed a specific group name)
    q_lower = (question or "").lower()
    mentioned_key = None
    for key in series.index:
        if str(key).lower() in q_lower:
            mentioned_key = key
            break

    top_n = series.head(5)

    return {
        "mode": mode,
        "group_column": group_col,
        "value_column": value_col,
        "top_groups": [
            {"name": str(idx), "value": float(val)} for idx, val in top_n.items()
        ],
        "mentioned_entity": (
            {"name": str(mentioned_key), "value": float(series.loc[mentioned_key])}
            if mentioned_key is not None else None
        ),
        "total_sum": total_sum,
    }


@app.route("/ask", methods=["POST"])
def ask():
    from pandas import DataFrame
    global DATAFRAME

    data = request.get_json() or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided."}), 400

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    agg_info = None
    if isinstance(DATAFRAME, DataFrame) and not DATAFRAME.empty:
        try:
            agg_info = compute_aggregation_for_question(DATAFRAME, question)
        except Exception as e:
            print("ERROR in compute_aggregation_for_question:", e)
            agg_info = None

    if isinstance(DATAFRAME, DataFrame) and not DATAFRAME.empty:
        sample = DATAFRAME.head(10).to_dict(orient="records")
        col_metadata = {
            "columns": list(DATAFRAME.columns),
            "dtypes": DATAFRAME.dtypes.astype(str).to_dict()
        }

        if agg_info:
            messages.append({
                "role": "system",
                "content": (
                    "You are inside a supply-chain / commercial analytics dashboard. "
                    "The backend has ALREADY computed correct aggregations over the full dataset. "
                    "You MUST use those numeric values exactly and never make up or change any numbers.\n\n"
                    "Column metadata:\n"
                    f"{json.dumps(col_metadata, ensure_ascii=False)}\n\n"
                    "Backend aggregation for the user's question:\n"
                    f"{json.dumps(agg_info, ensure_ascii=False)}\n\n"
                    "Small preview of raw rows for context (do NOT recompute from this):\n"
                    f"{sample}\n\n"
                    "Explain the results in at most 2–3 short sentences in simple English. "
                    "Mention clearly which column was used for grouping and which for the numeric value. "
                    "Also mention which aggregation mode was used (sum/max/min/avg/count)."
                ),
            })
        else:
            messages.append({
                "role": "system",
                "content": (
                    "You are inside a supply-chain dashboard. "
                    "No reliable aggregation could be computed automatically, "
                    "so just discuss the data at a high level.\n\n"
                    "Column metadata:\n"
                    f"{json.dumps(col_metadata, ensure_ascii=False)}\n\n"
                    "Sample rows:\n"
                    f"{sample}\n"
                ),
            })
    else:
        messages.append({
            "role": "system",
            "content": (
                "No dataset is currently uploaded. "
                "Answer using general supply-chain / business knowledge in 2–3 short sentences."
            ),
        })

    messages.append({"role": "user", "content": question})

    try:
        resp = client.chat.completions.create(
            model="gpt-5-mini",
            messages=messages,
        )
        answer_text = resp.choices[0].message.content
    except Exception as e:
        print("ERROR calling GPT:", e)
        return jsonify({"error": f"Error calling GPT: {e}"}), 500

    chart_labels, chart_values = [], []
    if isinstance(DATAFRAME, DataFrame) and not DATAFRAME.empty:
        chart_keywords = ["chart", "plot", "graph", "trend", "bar", "line", "pie", "visual", "show"]
        if any(k in question.lower() for k in chart_keywords):
            if agg_info:
                chart_labels = [entry["name"] for entry in agg_info["top_groups"]]
                chart_values = [entry["value"] for entry in agg_info["top_groups"]]
            else:
                chart_labels, chart_values = build_chart_from_df(DATAFRAME, question)

    return jsonify({
        "answer": answer_text,
        "chart_labels": chart_labels,
        "chart_values": chart_values,
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
