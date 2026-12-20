import sys
def strip(t, colors=("red", "blue")):
    out, i = [], 0
    while True:
        hits = [(t.find(r"\textcolor{%s}{" % c, i), c) for c in colors]
        hits = [h for h in hits if h[0] >= 0]
        if not hits: out.append(t[i:]); break
        k, c = min(hits); out.append(t[i:k]); j = k + len(r"\textcolor{%s}{" % c); depth = 1; s = j
        while depth:
            if t[j] == "{" and t[j-1] != "\\": depth += 1
            elif t[j] == "}" and t[j-1] != "\\": depth -= 1
            j += 1
        out.append(strip(t[s:j-1], colors)); i = j
    return "".join(out)
src, dst = sys.argv[1], sys.argv[2]
t = strip(open(src, encoding="utf-8").read())
open(dst, "w", encoding="utf-8").write(t)
print("remaining textcolor:", t.count(r"\textcolor"))
