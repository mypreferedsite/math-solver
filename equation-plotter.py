#!/usr/bin/env python3
"""
Two-Equation Plotter
====================
A small desktop form: type two equations y = f(x), press Plot, and see both curves in one
graph, together with the points where they cross.

Run:       python equation_plotter.py
Self-test: python equation_plotter.py --selftest
Demo PNG:  python equation_plotter.py --demo graph.png   (no window needed)

Needs: Python 3.8+, numpy and matplotlib   (pip install numpy matplotlib)
       tkinter (included with Python on Windows and macOS; on Ubuntu/Debian: sudo apt install python3-tk)

How to type equations
    x^2 - 4        powers with ^ or **          2x + 1     the * can be left out
    sin(x)  cos(x)  tan(x)  exp(x)  sqrt(x)  abs(x)  ln(x) natural log  log(x) base 10  log2(x)
    pi  e          constants                    3          a horizontal line
    "y =" at the start is allowed, e.g.  y = 3x - 2
"""
import ast
import math
import re
import sys

import numpy as np

# ----------------------------------------------------------------------------------------
# 1. Reading an equation safely
# ----------------------------------------------------------------------------------------

FUNCS = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
         "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs,
         "ln": np.log, "log": np.log10, "log10": np.log10, "log2": np.log2, "floor": np.floor, "ceil": np.ceil}
CONSTS = {"pi": math.pi, "e": math.e}
_FN = "|".join(sorted(FUNCS, key=len, reverse=True))


class EquationError(ValueError):
    """The text could not be understood as an equation; the message is shown to the user."""


def preprocess(text):
    s = text.strip().lower().replace("^", "**").replace("×", "*").replace("−", "-").replace("÷", "/").replace("π", "pi")
    s = re.sub(r"^\s*(y|f\s*\(\s*x\s*\))\s*=\s*", "", s)
    if "=" in s:
        raise EquationError("Type only the right-hand side, e.g.  x^2 - 4  (no '=' sign).")
    if not s:
        raise EquationError("The equation is empty.")
    s = s.replace(",", ".") if re.fullmatch(r"[\d,\s]+", s) else s
    # implicit multiplication:  2x -> 2*x,  3(x+1) -> 3*(x+1),  2sin(x) -> 2*sin(x),  x(x+1),  (x+1)(x-1),  2pi
    nxt = r"(?=(?:x\b|pi\b|e\b(?![+\-]?\d)|(?:%s)\s*\(|\())" % _FN
    s = re.sub(r"(?<![\w.])(\d+\.?\d*|\.\d+)\s*" + nxt, r"\1*", s)
    s = re.sub(r"(\bx|\bpi|\))\s*" + nxt, r"\1*", s)
    s = re.sub(r"(\))\s*(?=\d)", r"\1*", s)
    return s


def _check(node):
    ok = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd, ast.Load)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise EquationError("Only numbers are allowed.")
    elif isinstance(node, ast.Name):
        if node.id != "x" and node.id not in CONSTS and node.id not in FUNCS:
            raise EquationError("Unknown name '%s'. Use x, pi, e or a function such as sin(x)." % node.id)
    elif isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id in FUNCS) or node.keywords or len(node.args) != 1:
            raise EquationError("Functions must be used like sin(x), with exactly one argument.")
    elif not isinstance(node, ok):
        raise EquationError("This symbol is not allowed in an equation.")
    for child in ast.iter_child_nodes(node):
        _check(child)


def compile_equation(text):
    """Return a function f(x_array) -> y_array (NaN where undefined)."""
    s = preprocess(text)
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        raise EquationError("Could not read '%s'. Check the brackets and operators." % text.strip())
    _check(tree)
    code = compile(tree, "<equation>", "eval")
    env = dict(FUNCS); env.update(CONSTS)

    def f(x):
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            try:
                y = eval(code, {"__builtins__": {}}, dict(env, x=x))
            except (ZeroDivisionError, OverflowError, ValueError):
                y = np.full_like(x, np.nan)
        y = np.asarray(y, dtype=float) * np.ones_like(x)
        y = np.where(np.isfinite(y) & (np.abs(y) < 1e9), y, np.nan)
        return y
    return f


# ----------------------------------------------------------------------------------------
# 2. Crossing points and drawing
# ----------------------------------------------------------------------------------------

def intersections(f, g, xmin, xmax, n=6001):
    """x, y of the points where the two curves cross inside [xmin, xmax]."""
    xs = np.linspace(xmin, xmax, n)
    d = f(xs) - g(xs)
    found = []
    for i in range(n - 1):
        a, b = d[i], d[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        if a == 0:
            found.append(xs[i])
        elif a * b < 0:
            lo, hi = xs[i], xs[i + 1]
            for _ in range(60):
                mid = (lo + hi) / 2
                dm = f(np.array([mid]))[0] - g(np.array([mid]))[0]
                if np.sign(dm) == np.sign(a):
                    lo = mid
                else:
                    hi = mid
            r = (lo + hi) / 2
            fy, gy = f(np.array([r]))[0], g(np.array([r]))[0]
            if np.isfinite(fy) and np.isfinite(gy) and abs(fy - gy) <= 1e-6 * (1 + abs(fy)):   # rejects jumps such as tan(x)
                found.append(r)
    if np.isfinite(d[-1]) and d[-1] == 0:
        found.append(xs[-1])
    pts = []
    for r in found:
        if not pts or abs(r - pts[-1][0]) > (xmax - xmin) * 1e-6:
            pts.append((float(r), float(f(np.array([r]))[0])))
    return pts


def draw(ax, text1, text2, xmin, xmax, ymin=None, ymax=None, show_cross=True):
    """Draw both curves on a matplotlib Axes. Returns the list of crossing points."""
    if not (np.isfinite(xmin) and np.isfinite(xmax)) or xmin >= xmax:
        raise EquationError("x min must be smaller than x max.")
    f, g = compile_equation(text1), compile_equation(text2)
    xs = np.linspace(xmin, xmax, 2000)
    y1, y2 = f(xs), g(xs)
    # choose the visible y range: the user's, or an automatic one that ignores huge spikes (tan, 1/x)
    if ymin is not None and ymax is not None:
        if ymin >= ymax:
            raise EquationError("y min must be smaller than y max.")
        lo, hi = ymin, ymax
    else:
        vals = np.concatenate([y1[np.isfinite(y1)], y2[np.isfinite(y2)]])
        if vals.size == 0:
            raise EquationError("Neither equation has any value in this x range.")
        lo, hi = float(vals.min()), float(vals.max())
        p5, p95 = np.percentile(vals, [5, 95])
        if (hi - lo) > 10 * (p95 - p5):
            lo, hi = float(p5), float(p95)
        pad = (hi - lo) * .12 or 1.0
        lo, hi = lo - pad, hi + pad
    span = hi - lo
    ys = []
    for y in (y1, y2):          # lift the pen across gaps such as the asymptotes of tan(x) and 1/x
        y = y.copy()
        jump = np.abs(np.diff(y)) > span
        y[1:][jump] = np.nan
        ys.append(y)
    y1, y2 = ys
    ax.clear()
    ax.axhline(0, color="#888888", lw=.8); ax.axvline(0, color="#888888", lw=.8)
    ax.plot(xs, y1, color="#0E7C86", lw=2.2, label="y = " + text1.strip().removeprefix("y=").strip())
    ax.plot(xs, y2, color="#E67E22", lw=2.2, label="y = " + text2.strip().removeprefix("y=").strip())
    pts = intersections(f, g, xmin, xmax) if show_cross else []
    pts = [p for p in pts if lo <= p[1] <= hi]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color="#C0392B", ms=7, zorder=5, label="crossing points")
        for px, py in pts[:12]:
            ax.annotate("(%.3g, %.3g)" % (px, py), (px, py), textcoords="offset points", xytext=(7, 7), fontsize=8, color="#C0392B",
                        bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=.85))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(True, alpha=.3)
    ax.legend(loc="best", fontsize=9, framealpha=.9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    return pts


# ----------------------------------------------------------------------------------------
# 3. The window (tkinter is imported only here, so the self-test works without it)
# ----------------------------------------------------------------------------------------

EXAMPLES = [("Parabola and line", "x^2 - 4", "2x + 1"), ("Supply and demand (price vs quantity)", "0.5x + 10", "50 - 0.5x"),
            ("sine and cosine", "sin(x)", "cos(x)"), ("Exponential and line", "exp(x)", "x + 2"),
            ("Cubic and parabola", "x^3 - 3x", "x^2 - 2"), ("Hyperbola and line", "1/x", "0.5x")]


def main():
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    except ImportError as e:
        print("Missing component: %s\nInstall with:  pip install numpy matplotlib\n(on Ubuntu/Debian tkinter: sudo apt install python3-tk)" % e)
        sys.exit(1)

    root = tk.Tk()
    root.title("Two-Equation Plotter")
    root.minsize(900, 640)
    try:
        ttk.Style().theme_use("clam")
    except Exception:
        pass
    top = ttk.Frame(root, padding=10)
    top.pack(fill="x")
    ttk.Label(top, text="Type two equations and see both curves in one graph", font=("Helvetica", 14, "bold")).grid(row=0, column=0, columnspan=8, sticky="w")
    ttk.Label(top, text="Use x as the variable, e.g.  x^2 - 4,  2x + 1,  sin(x),  exp(x),  sqrt(x),  ln(x)", foreground="#555555").grid(row=1, column=0, columnspan=8, sticky="w", pady=(0, 8))
    v1, v2 = tk.StringVar(value=EXAMPLES[0][1]), tk.StringVar(value=EXAMPLES[0][2])
    vx0, vx1, vy0, vy1 = tk.StringVar(value="-6"), tk.StringVar(value="6"), tk.StringVar(), tk.StringVar()
    ttk.Label(top, text="Equation 1:   y =", foreground="#0E7C86", font=("Helvetica", 10, "bold")).grid(row=2, column=0, sticky="w")
    e1 = ttk.Entry(top, textvariable=v1, width=34); e1.grid(row=2, column=1, columnspan=3, sticky="w", padx=6, pady=2)
    ttk.Label(top, text="Equation 2:   y =", foreground="#E67E22", font=("Helvetica", 10, "bold")).grid(row=3, column=0, sticky="w")
    e2 = ttk.Entry(top, textvariable=v2, width=34); e2.grid(row=3, column=1, columnspan=3, sticky="w", padx=6, pady=2)
    ttk.Label(top, text="x from").grid(row=2, column=4, sticky="e"); ttk.Entry(top, textvariable=vx0, width=7).grid(row=2, column=5, padx=4)
    ttk.Label(top, text="to").grid(row=2, column=6, sticky="e"); ttk.Entry(top, textvariable=vx1, width=7).grid(row=2, column=7, padx=4)
    ttk.Label(top, text="y from").grid(row=3, column=4, sticky="e"); ttk.Entry(top, textvariable=vy0, width=7).grid(row=3, column=5, padx=4)
    ttk.Label(top, text="to").grid(row=3, column=6, sticky="e"); ttk.Entry(top, textvariable=vy1, width=7).grid(row=3, column=7, padx=4)
    ttk.Label(top, text="(leave y empty for automatic)", foreground="#777777").grid(row=4, column=4, columnspan=4, sticky="e")
    btns = ttk.Frame(top); btns.grid(row=4, column=0, columnspan=4, sticky="w", pady=6)
    status = tk.StringVar()
    fig = Figure(figsize=(8, 5), dpi=100)
    ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=root)
    info = ttk.Label(root, textvariable=status, wraplength=860, justify="left", padding=(10, 4))

    def num(var, name, allow_empty=False):
        t = var.get().strip().replace(",", ".")
        if not t and allow_empty:
            return None
        try:
            return float(t)
        except ValueError:
            raise EquationError("'%s' is not a number (%s)." % (t, name))

    def plot(event=None):
        try:
            pts = draw(ax, v1.get(), v2.get(), num(vx0, "x from"), num(vx1, "x to"), num(vy0, "y from", True), num(vy1, "y to", True))
            if pts:
                status.set("The curves cross at %d point(s):   " % len(pts) + "   ".join("(%.4g, %.4g)" % p for p in pts[:10]))
            else:
                status.set("The curves do not cross in this x range.")
            info.configure(foreground="#14284B")
        except EquationError as e:
            status.set("Problem: %s" % e)
            info.configure(foreground="#C0392B")
            return
        fig.tight_layout()
        canvas.draw()

    def save():
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf")])
        if path:
            fig.savefig(path, dpi=200, bbox_inches="tight")
            status.set("Saved to " + path)

    def load_example(event=None):
        i = combo.current()
        if i >= 0:
            v1.set(EXAMPLES[i][1]); v2.set(EXAMPLES[i][2])
            if i == 1:
                vx0.set("0"); vx1.set("100")
            else:
                vx0.set("-6"); vx1.set("6")
            vy0.set(""); vy1.set("")
            plot()

    ttk.Button(btns, text="Plot", command=plot).pack(side="left")
    ttk.Button(btns, text="Save image", command=save).pack(side="left", padx=6)
    combo = ttk.Combobox(btns, values=[e[0] for e in EXAMPLES], state="readonly", width=34)
    combo.set("Load an example..."); combo.pack(side="left", padx=6); combo.bind("<<ComboboxSelected>>", load_example)
    for w in (e1, e2):
        w.bind("<Return>", plot)
    info.pack(fill="x")
    toolbar = NavigationToolbar2Tk(canvas, root, pack_toolbar=False)
    toolbar.update(); toolbar.pack(side="bottom", fill="x")
    canvas.get_tk_widget().pack(fill="both", expand=True)
    plot()
    root.mainloop()


# ----------------------------------------------------------------------------------------
# 4. Self-test and demo (no window needed)
# ----------------------------------------------------------------------------------------

def selftest():
    def val(t, x=3.0):
        return float(compile_equation(t)(np.array([x]))[0])
    cases = [("x^2 - 4", 3, 5), ("2x + 1", 3, 7), ("y = 3x - 2", 3, 7), ("3(x+1)", 3, 12), ("2sin(x)", math.pi / 2, 2), ("x(x+1)", 3, 12), ("(x+1)(x-1)", 3, 8),
             ("2pi", 0, 2 * math.pi), ("e^x", 1, math.e), ("1e3", 0, 1000), ("sqrt(16)", 0, 4), ("ln(e)", 0, 1), ("log(1000)", 0, 3), ("-x^2", 3, -9),
             ("sin(x)^2 + cos(x)^2", 0.7, 1), ("5", 3, 5), ("2^3^2", 0, 512), ("1/x", 4, .25), ("0.5x + 10", 40, 30)]
    for t, x, want in cases:
        got = val(t, x)
        assert abs(got - want) < 1e-9, (t, x, got, want)
    assert np.isnan(val("sqrt(x)", -1)) and np.isnan(val("1/x", 0)) and np.isnan(val("ln(x)", -2))
    for bad in ["__import__('os').system('x')", "x.__class__", "open('f')", "x +", "y = x = 2", "", "foo(x)", "sin(x, 2)", "[1,2]", "lambda: 1", "'a'"]:
        try:
            compile_equation(bad)
        except EquationError:
            continue
        raise AssertionError("accepted bad input: %r" % bad)
    p = intersections(compile_equation("x^2-4"), compile_equation("2x+1"), -6, 6)
    assert len(p) == 2 and abs(p[0][0] - (1 - math.sqrt(6))) < 1e-9 and abs(p[1][0] - (1 + math.sqrt(6))) < 1e-9, p
    p = intersections(compile_equation("0.5x+10"), compile_equation("50-0.5x"), 0, 100)
    assert len(p) == 1 and abs(p[0][0] - 40) < 1e-9 and abs(p[0][1] - 30) < 1e-9, p
    assert len(intersections(compile_equation("tan(x)"), compile_equation("100"), -3, 3)) == 2   # genuine crossings, no false ones at the asymptote
    assert len(intersections(compile_equation("tan(x)"), compile_equation("x"), 1.0, 1.5)) == 0
    assert len(intersections(compile_equation("x"), compile_equation("x+1"), -5, 5)) == 0
    p = intersections(compile_equation("sin(x)"), compile_equation("cos(x)"), -6, 6)
    assert len(p) == 4, p
    print("Self-test passed: %d equations read correctly, %d bad inputs rejected, crossing points found." % (len(cases), 11))


def demo(path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 5), dpi=120)
    ax = fig.add_subplot(111)
    pts = draw(ax, "x^2 - 4", "2x + 1", -6, 6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("Saved", path, "crossing points:", pts)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--demo" in sys.argv:
        demo(sys.argv[sys.argv.index("--demo") + 1] if len(sys.argv) > sys.argv.index("--demo") + 1 else "graph.png")
    else:
        main()
