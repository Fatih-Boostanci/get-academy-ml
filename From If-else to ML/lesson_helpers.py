"""
Small helpers for the lesson "From If/Else to Machine Learning".

You do NOT need to read this file to follow the lesson.
It only contains presentation code: turning a trained tree into readable
if/else code, and building the small web app. All the machine learning
happens in the notebook itself.
"""
import html
import json
import re

from IPython.display import HTML, Markdown, display


# ---------------------------------------------------------------------------
# 1. A trained decision tree -> ordinary if/else code
# ---------------------------------------------------------------------------
def _answer(model, node):
    """The answer of a node if every path below it gives the same answer, otherwise None.

    scikit-learn sometimes splits a group where both halves get the same answer
    (one half is just more certain). Showing "if ...: Pass else: Pass" would only
    confuse, so we skip those questions. The predictions stay exactly the same.
    """
    tree = model.tree_
    if tree.children_left[node] == -1:                       # a leaf: no more questions
        return str(model.classes_[tree.value[node][0].argmax()])
    left, right = _answer(model, tree.children_left[node]), _answer(model, tree.children_right[node])
    return left if left == right else None


def _walk(model, features, syntax, node=0, level=1):
    """Visit the tree from the root downwards and return lines of code."""
    tree, pad = model.tree_, "    " * level
    if _answer(model, node):
        return [pad + syntax["return"].format(_answer(model, node))]
    name = syntax["name"](features[tree.feature[node]])
    lines = [pad + syntax["if"].format(name, _cut(tree.threshold[node]))]
    lines += _walk(model, features, syntax, tree.children_left[node], level + 1)
    lines += [pad + syntax["else"]]
    lines += _walk(model, features, syntax, tree.children_right[node], level + 1)
    if syntax["end"]:
        lines += [pad + syntax["end"]]
    return lines


def _cut(value):
    """The data has 2 decimals, so every cut-off has at most 3 (it lies halfway between two values)."""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _camel(name):
    first, *rest = name.split("_")
    return first.lower() + "".join(rest)


_LANGUAGES = {
    "python": ("Python", "def predict(student):", None, {
        "name": lambda f: f'student["{f}"]', "if": "if {} <= {}:", "else": "else:",
        "return": 'return "{}"', "end": ""}),
    "javascript": ("JavaScript", "function predict(student) {", "}", {
        "name": lambda f: "student." + _camel(f), "if": "if ({} <= {}) {{", "else": "} else {",
        "return": 'return "{}";', "end": "}"}),
    "csharp": ("C#", "string Predict(Student student)\n{", "}", {
        "name": lambda f: "student." + f.replace("_", ""), "if": "if ({} <= {}) {{", "else": "} else {",
        "return": 'return "{}";', "end": "}"}),
}


def tree_to_code(model, features, language="python"):
    """Return the trained tree as source code in Python, JavaScript or C#."""
    _, head, tail, syntax = _LANGUAGES[language]
    lines = [head] + _walk(model, list(features), syntax)
    return "\n".join(lines + ([tail] if tail else []))


def show_as_code(model, features, *languages):
    """Show the trained tree as if/else code. Several languages are shown side by side."""
    languages = languages or ("python",)
    if len(languages) == 1:
        code = tree_to_code(model, features, languages[0])
        display(Markdown(f"```{languages[0]}\n{code}\n```"))
        return
    columns = ""
    for language in languages:
        code = html.escape(tree_to_code(model, features, language), quote=False)
        code = code.replace("    ", "  ")                      # narrower indentation, so that all columns fit on screen
        code = re.sub(r"\b(if|else|return|def|function|string)\b", r'<b style="color:#2457d6">\1</b>', code)
        columns += (f'<div style="flex:1 1 auto;max-width:100%"><div style="font:700 15px system-ui,sans-serif;margin-bottom:6px;'
                    f'color:#1f2a4d">{_LANGUAGES[language][0]}</div><pre style="margin:0;font:12px/1.6 Menlo,Consolas,'
                    f'monospace;color:#1f2a4d;background:none;white-space:pre;overflow-x:auto">{code}</pre></div>')
    display(HTML(f'<div style="display:flex;flex-wrap:wrap;gap:14px;background:#f5f7fd;border:1px solid #c5cde4;'
                 f'border-radius:8px;padding:14px;text-align:left">{columns}</div>'))


# ---------------------------------------------------------------------------
# 2. A trained decision tree -> a small web app (plain HTML + JavaScript)
# ---------------------------------------------------------------------------
def _tree_to_dict(model, features, node=0):
    tree = model.tree_
    if _answer(model, node):
        return {"answer": _answer(model, node)}
    return {"feature": features[tree.feature[node]], "cut": float(_cut(tree.threshold[node])),
            "yes": _tree_to_dict(model, features, tree.children_left[node]),
            "no": _tree_to_dict(model, features, tree.children_right[node])}


_APP = """
<div id="pp-app">
<style>
#pp-app{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:760px;margin:12px 0;padding:24px;
  border:2px solid #1f2a4d;border-radius:12px;background:#fff;color:#1f2a4d;box-sizing:border-box}
#pp-app h2{margin:0 0 4px;font-size:22px;color:#1f2a4d}
#pp-app p{margin:0 0 16px;color:#4a5578;font-size:15px}
#pp-app label{display:grid;grid-template-columns:200px 1fr 60px;gap:14px;align-items:center;margin:12px 0;font-size:16px}
#pp-app input{width:100%;accent-color:#2f66e8}
#pp-app output{text-align:right;font-weight:700;font-variant-numeric:tabular-nums}
#pp-app button{margin-top:8px;padding:11px 26px;font-size:16px;font-weight:700;color:#fff;background:#2f66e8;
  border:0;border-radius:8px;cursor:pointer}
#pp-app button:focus-visible{outline:3px solid #f28c28;outline-offset:2px}
#pp-app .pp-answer{margin-top:18px;font-size:26px;font-weight:800}
#pp-app ol{margin:8px 0 0;padding-left:22px;font-size:15px;line-height:1.7;color:#1f2a4d}
#pp-app small{display:block;margin-top:16px;color:#5b6480;font-size:13px}
</style>
<h2>Will this student pass?</h2>
<p>Move the sliders, then press the button.</p>
<div class="pp-form"></div>
<button type="button">Predict</button>
<div class="pp-answer" aria-live="polite"></div>
<ol class="pp-path"></ol>
<small>Teaching demo, trained on synthetic data. Do not use it to make decisions about real students.</small>
<script>
(() => {
  const app = document.currentScript ? document.currentScript.closest("#pp-app")
            : [...document.querySelectorAll("#pp-app")].pop();
  const model  = __MODEL__;      // <- the trained tree. This is everything the app knows.
  const fields = __FIELDS__;

  const form = app.querySelector(".pp-form");
  form.innerHTML = fields.map(f => `
    <label><span>${f.label}</span>
      <input type="range" name="${f.name}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.start}">
      <output>${f.start}</output></label>`).join("");
  form.addEventListener("input", e => {
    e.target.parentElement.querySelector("output").textContent = e.target.value;
    app.querySelector(".pp-answer").textContent = "";
    app.querySelector(".pp-path").innerHTML = "";
  });

  function predict(student) {    // walk down the tree: one if/else per step
    const path = [];
    let node = model;
    while (node.feature) {
      const yes = student[node.feature] <= node.cut;
      const label = fields.find(f => f.name === node.feature).label;
      path.push(`${label} is ${student[node.feature]}: ${yes ? "at or below" : "above"} ${node.cut}`);
      node = yes ? node.yes : node.no;
    }
    return { answer: node.answer, path };
  }

  app.querySelector("button").addEventListener("click", () => {
    const student = Object.fromEntries([...form.querySelectorAll("input")].map(i => [i.name, Number(i.value)]));
    const { answer, path } = predict(student);
    const box = app.querySelector(".pp-answer");
    box.textContent = answer === "Pass" ? "\\u2705 Prediction: Pass" : "\\u26A0\\uFE0F Prediction: Fail. Offer help early!";
    box.style.color = answer === "Pass" ? "#1b7a34" : "#b3261e";
    app.querySelector(".pp-path").innerHTML = path.map(p => `<li>${p}</li>`).join("");
  });
})();
</script>
</div>
"""


def build_app(model, data, file_name="pass_predictor.html"):
    """Put the trained tree inside a small web page, save it as a file and show it here."""
    fields = []
    for name in data.columns:
        hours = data[name].max() < 24
        low, high = (0, 12) if hours else (0, 100)
        fields.append({"name": name, "label": name.replace("_", " ").replace("Percent", "(%)"), "min": low, "max": high,
                       "step": 0.5 if hours else 1, "start": 5 if hours else 60})
    page = (_APP.replace("__MODEL__", json.dumps(_tree_to_dict(model, list(data.columns))))
                .replace("__FIELDS__", json.dumps(fields)))
    with open(file_name, "w", encoding="utf-8") as f:
        f.write('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                "<title>Will this student pass?</title></head><body>" + page + "</body></html>")
    print(f"Saved as {file_name}. Open it in any browser: it runs without Python.")
    display(HTML(page))
