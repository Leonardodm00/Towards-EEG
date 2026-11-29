r"""The five equations of the twins' deck, typeset with LaTeX and written as PDF, SVG and PNG (transparent,
600 dpi) into the pack's equations/ folder, with their LaTeX source.

Usage:  python deck_equations.py --out ../equations
Needs pdflatex (standalone, amsmath) and pdftocairo (poppler).
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

EQUATIONS = {
    "E1_h_current": r"""
I_h(V,t) = \bar g_h\, m(t)\,\bigl(V - E_h\bigr), \qquad
\frac{\mathrm{d}m}{\mathrm{d}t} = \frac{m_\infty(V) - m(t)}{\kappa_\tau\,\tau_h(V)}, \qquad
m_\infty(V) = \frac{1}{1 + e^{\,(V - v_h - \Delta v_h)/k}}
""",
    "E2_mismatch": r"""
L(\theta) = \sum_{b} c_b\,\frac{\mathrm{RMSD}_b(\theta)}{D_b}, \qquad
L_2(\theta) = \sum_{b} c_b \left(\frac{\mathrm{RMSD}_b(\theta)}{D_b}\right)^{2}, \qquad
\theta = (C_m, R_m, R_a, \bar g_h, \kappa_\tau)
""",
    "E3_error": r"""
e_p = \ln\frac{p^{\mathrm{fit}}}{p^{\mathrm{true}}} \quad \text{for each setting } p \text{ and each twin;} \qquad
\text{pass: } \operatorname*{median}_{\text{10 twins}} |e_p| \le
\begin{cases} \ln 1.25 & p \in \{C_m, \bar g_h\} \\ \ln 1.5 & p = \kappa_\tau \end{cases}
""",
    "E4_hidden_shift": r"""
\bar g_h\, m_\infty(V) \;\approx\; \underbrace{\bar g_h\, e^{\Delta v_h/k}}_{\mathclap{\text{only this product is seen}}}
\; e^{-(V - v_h)/k} \qquad \text{when } V - v_h - \Delta v_h \gg k
""",
    "E5_thickness": r"""
A = \pi d \ell, \quad r_a = \frac{4 R_a\, \ell}{\pi d^2}
\quad\Longrightarrow\quad d^{\mathrm{true}} = 1.5\, d^{\mathrm{fit}}:\;\;
C_m^{\mathrm{fit}} = 1.5\, C_m^{\mathrm{true}}, \;\; \bar g_h^{\mathrm{fit}} = 1.5\, \bar g_h^{\mathrm{true}}, \;\;
R_m^{\mathrm{fit}} = \frac{R_m^{\mathrm{true}}}{1.5}, \;\; R_a^{\mathrm{fit}} = \frac{R_a^{\mathrm{true}}}{1.5^{2}}
""",
}

PREAMBLE = r"""\documentclass[border=4pt,varwidth=false]{standalone}
\usepackage{amsmath,amssymb,mathtools}
\begin{document}
$\displaystyle %s$
\end{document}
"""


def build(name, body, out):
    with tempfile.TemporaryDirectory() as td:
        tex = Path(td) / (name + ".tex")
        tex.write_text(PREAMBLE % body.strip(), encoding="utf-8")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=td,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit("pdflatex failed for %s:\n%s" % (name, r.stdout[-2000:]))
        pdf = Path(td) / (name + ".pdf")
        (out / (name + ".pdf")).write_bytes(pdf.read_bytes())
        subprocess.run(["pdftocairo", "-svg", str(pdf), str(out / (name + ".svg"))], check=True)
        subprocess.run(["pdftocairo", "-png", "-r", "600", "-transp", "-singlefile", str(pdf), str(out / name)],
                       check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = ["% The five equations of the twins' deck (one per standalone file when built by deck_equations.py)."]
    for name, body in EQUATIONS.items():
        build(name, body, out)
        src.append("%% %s\n\\[\n%s\n\\]\n" % (name, body.strip()))
        print("wrote", name)
    (out / "equations.tex").write_text("\n".join(src), encoding="utf-8")


if __name__ == "__main__":
    main()
