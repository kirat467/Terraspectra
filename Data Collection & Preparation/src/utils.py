"""Small helpers shared by the scripts."""
import json
import os


def read_json(path, default=None):
    """Return the parsed JSON file, or `default` ({} if not given) when the file does not exist."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {} if default is None else default


def make_dirs(*dirs):
    """Create every directory in `dirs` (no error if it already exists)."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def md_table(df):
    """Render a pandas DataFrame as a Markdown table."""
    if df is None or len(df) == 0:
        return "_(no data)_\n"
    cols = [str(c) for c in df.columns]
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, row in df.iterrows():
        out += "| " + " | ".join(str(v) for v in row.values) + " |\n"
    return out
