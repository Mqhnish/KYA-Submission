# Builds the deck from src/ into one offline HTML file, with the dashboard's fonts embedded.
# Usage: python report/slides/build.py [output]   (default: report/slides/index.html)
from scores import saved_scores
import re, glob, os, sys, base64
G = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(G, "..", "..", "dashboard", "fonts")
read = lambda p: open(p, encoding="utf-8").read()

def fonts_css():
    """Anek Latin and Mukta (SIL OFL 1.1, see dashboard/fonts) as data URIs, so the deck needs no other file."""
    css = re.sub(r"/\*.*?\*/", "", read(os.path.join(FONTS, "fonts.css")), flags=re.S)
    def inline(m):
        data = base64.b64encode(open(os.path.join(FONTS, m.group(1)), "rb").read()).decode()
        return f"url(data:font/woff2;base64,{data})"
    css = re.sub(r"url\(([\w.-]+\.woff2)\)", inline, css).strip()
    # Mukta's x-height is 0.47 em against Helvetica's 0.52, which the layout was drawn for: scale Mukta only.
    css = css.replace('font-family: "Mukta";', 'font-family: "Mukta"; size-adjust: 110%;')
    return "/* Anek Latin and Mukta by Ek Type, SIL Open Font License 1.1 */\n" + css

head, tail = read(f"{G}/src/head.html"), read(f"{G}/src/tail.html")
css, js = [], []
for f in sorted(glob.glob(f"{G}/src/slides/*.html")):
    t = read(f)
    css += [f"/* {os.path.basename(f)} */\n" + m for m in re.findall(r"<style>(.*?)</style>", t, re.S)]
    js += [f"/* {os.path.basename(f)} */\n" + m for m in re.findall(r"<script>(.*?)</script>", t, re.S)]
head = head.replace("/*SAVED_RESULTS*/", saved_scores())
out = head.replace("/*FONTS*/", fonts_css()).replace("/*SLIDE_CSS*/", "\n".join(css)) + "<script>\n" + "\n".join(js) + "\n</script>\n" + tail
dst = sys.argv[1] if len(sys.argv) > 1 else f"{G}/index.html"
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
open(dst, "w", encoding="utf-8", newline="\n").write(out)
print(dst, len(out))
