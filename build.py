"""page.html + numbers + code/controllers/x2/ -> site/index.html and site/data.js.   python3 build.py NUMBERS.json CODEMAP.json"""
import html, json, re, subprocess, sys
from pathlib import Path
from types import SimpleNamespace as N
H = Path(__file__).resolve().parent
ns = lambda o: N(**{k: ns(v) for k, v in o.items()}) if isinstance(o, dict) and all(re.fullmatch(r"[A-Za-z_]\w*", k) for k in o) else {k: ns(v) for k, v in o.items()} if isinstance(o, dict) else o
raw, cmap = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); D, C = ns(raw), ns(cmap); R = D.results
FILES = "plan.c", "estimator.c", "controller.py"
for x in FILES:
    assert (H / "code/controllers/x2" / x).stat().st_size == cmap["files"][x]["bytes"], (x, "code map is older than the code")
f = lambda x, n=0: f"{x:.{n}f}"
n = lambda x: f"{x:,}"
lines = lambda x: len((H / "code/controllers/x2" / x).read_text().rstrip("\n").split("\n"))
pc = lambda s, t: f(100 * raw["results"][s][t]["done"] / raw["results"][s][t]["of"])
TEX = []


def tex(s, display=False):
    TEX.append((s, display)); return f"\0{len(TEX) - 1}\0"


eq = lambda s: '<div class="equation">' + "".join(tex(part, True) for part in s.split(r"\qquad")) + "</div>"
NAMES = dict(net=("SuperMimic", "net"), ours=("Ours", "ours"))


def film(tag, title):
    r = raw["films"][tag]; assert r["finished"], tag; joint, away = f(r["joint_deg"], 1), f(r["world_cm"])
    return f'''<figure><video muted playsinline loop preload="none" data-film="films/{tag}.mp4" poster="posters/{tag}.webp" aria-label="{title}"></video><figcaption><h4>{title}</h4><p>{joint}°, {away} cm</p></figcaption></figure>'''


films = lambda *pairs: "".join(film(*p) for p in pairs)
upright = lambda: films(("run", "Running with turns"), ("hop", "Hopping on one leg"), ("fight", "Fighting steps"), ("dance", "Dancing"), ("getup", "Falling to the hands and getting up"), ("crouch", "Walking in a deep crouch"))
floor = lambda: films(("crawl", "Crawling"), ("crawlturn", "Crawling and turning"), ("roll", "Rolling forward from standing"), ("rollback", "Rolling forward from a squat"), ("risefromside", "Getting up from the side"), ("risefromfloor", "Getting up from the hands and knees"))
cartwheels = lambda: films(("cartwheel", "Cartwheel"), ("cartwheel2", "Cartwheel"), ("cartwheel3", "Cartwheel"))
backflips = lambda: films(("backflip", "Back flip"), ("backflip2", "Back flip"), ("backflip3", "Back flip"))
PARTS = dict(contact=("Contact and dynamics", "Forces on feet, hands, knees and trunk, with their derivatives"), plan=("Planning", "Replay the commands on their way, measure the cost of the plan, improve it in one backward sweep"), flips=("Flips and handstands", "Recognize them in the preview, crouch, launch and tuck, press up on the hands"),
             reference=("Reference", "Extend the preview and fit footsteps and speed to what the robot can do"), estimate=("State estimation", "Pose, velocity, friction, mass centre and command delay from the sensors"), base=("Frame", "Constants, data types and the link to Python"))


def parts():
    assert set(PARTS) | {"comment"} == set(cmap["count"]); order = sorted((p for p in PARTS if p != "base"), key=lambda p: -cmap["count"][p]) + ["base"]
    return "".join(f'''<button data-part="{p}" aria-pressed="{str(not i).lower()}"><b>{PARTS[p][0]}</b><i>{cmap["count"][p]} lines</i><span>{PARTS[p][1]}</span></button>''' for i, p in enumerate(order))


def rows():
    out, bold = [], lambda v, yes: f"<b>{v}</b>" if yes else v
    for s, title in (("corpus", "Everyday and mixed motions"), ("floor", "On the floor: crawling, rolling, getting up"), ("lafan", "LAFAN1: walking, running, jumping, fighting")):
        a = {t: raw["results"][s][t] for t in NAMES}; done, joint, away = max(x["done"] for x in a.values()), min(round(x["joint_deg"], 1) for x in a.values()), min(round(x["world_cm"]) for x in a.values())
        for i, t in enumerate(NAMES):
            x = a[t]; name, c = NAMES[t]; clips, d, of = x["clips"], x["done"], x["of"]; assert of == 3 * clips
            head = f'''<th rowspan="2" scope="rowgroup">{title}<small>{clips} motions</small></th>''' if not i else ""
            cells = bold(pc(s, t) + "%", d == done) + f" <small>{d} of {of}</small>", bold(f(x["joint_deg"], 1) + "°", round(x["joint_deg"], 1) == joint), bold(f(x["world_cm"]) + " cm", round(x["world_cm"]) == away)
            out.append(f'''<tr{" class=first" if not i else ""}>{head}<td class="who {c}">{name}</td>''' + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    return "".join(out)


gap = lambda s: int(pc(s, "net")) - int(pc(s, "ours"))
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def ratio():
    r = D.both.net.joint_deg / D.both.ours.joint_deg; assert 1.85 < r < 2.3, r
    return "twice"


def share():
    c = cmap["count"]; whole = sum(v for k, v in c.items() if k != "comment"); a, b = (c["contact"] + c["plan"]) / whole, c["estimate"] / whole; assert .27 < a < b < .36 and b > .31, (a, b)
    return "A third of them estimate the state of the robot, and nearly as many simulate it and improve the plan."


def headline():
    c, k = raw["results"]["cartwheel"]["ours"], raw["results"]["backflip"]["ours"]
    return f"On 47 motions that the agents never saw, from walking to jumping and fighting, the program finished {pc('lafan', 'ours')}% of the runs and the learned policy {pc('lafan', 'net')}%. On everyday motions the shares are {pc('corpus', 'ours')}% and {pc('corpus', 'net')}%, and on the floor {pc('floor', 'ours')}% and {pc('floor', 'net')}%. The program also completes {k['done']} of {k['of']} back flips and {c['done']} of {c['of']} cartwheels."


def finished():
    r = raw["results"]; o = r["lafan"]["ours"]; fell, again, t = o["early"], raw["time"]["done"], o["types"]; assert gap("floor") == 0 and gap("corpus") in (3, 4, 5) and gap("lafan") > 5
    worst, best = (f(t, key=lambda k: t[k][0] / t[k][1]).lower() for f in (min, max)); assert (worst, best) == ("aiming and stumbling", "walking"), (worst, best)
    return (f"On the floor, the program and the learned policy are equal. On everyday motions the program trails by {WORDS[gap('corpus')]} percentage points, and on LAFAN1 by {gap('lafan')}. It falls in every kind of motion, least often in {best}, and {fell[0]} of its {fell[1]} falls come within the first second, when the robot starts away from the reference. "
            f"</p><p>The numbers change a little from one execution to the next, because computing times vary. A second pass finished {again['sealed_lafan']} of {o['of']} runs on LAFAN1, {again['sealed_corpus']} of {r['corpus']['ours']['of']} on everyday motions and {again['sealed_floor']} of {r['floor']['ours']['of']} on the floor.")


def open_cases():
    r, h = raw["results"], raw["handstand"]; a, x, y = r["handstand"]["ours"], r["frontflip"]["ours"], r["sideflip"]["ours"]; assert not x["done"] and not y["done"] and a["done"] + h["stays"] + h["falls"] == a["of"]
    return (f"The program does not complete front flips or side flips yet: it falls in all {x['of'] + y['of']} runs. Handstands are only half solved. The {WORDS[a['of'] // 3]} test motions start upside down. In {a['done']} of {a['of']} runs the robot presses up and stays on its hands, but only after it has rested on its head for {100 * h['head'][0]:.0f} to {100 * h['head'][1]:.0f}% of the run. "
            f"In {h['stays']} runs it stays on its head for longer, and in {h['falls']} it falls.")


def slow():
    a = raw["time"]; assert not a["over"], "a step over 20 ms"
    t = a["ticks"]
    assert t[3] + t[4] == 0
    return f"In {100 * (t[0] + t[1]):.1f}% of the steps the command is ready within one simulation step of 5 ms, and in all others within two. The slowest step took {f(a['max'], 1)} ms, and {f(a['most'], 1)} ms in the runs of Table 1, for which the computer was busier. This is processor time. A robot has to reserve a core for the controller, because any other program on it would delay the commands further."


s = (H / "page.html").read_text()
s = re.sub(r"(?m)^\s*\{\{eq\('(.*)'\)\}\}\s*$", lambda m: eq(m[1].replace("\\\\", "\\")), s)   # formulas first: they contain braces
s = re.sub(r"\{\{tex\('(.*?)'\)\}\}", lambda m: tex(m[1].replace("\\\\", "\\")), s)
s = re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m.group(1))), s)
js = "const k=require(process.argv[1]);let d='';process.stdin.on('data',x=>d+=x).on('end',()=>console.log(JSON.stringify(JSON.parse(d).map(([s,b])=>k.renderToString(s,{displayMode:b,throwOnError:true})))))"
done = json.loads(subprocess.run(["node", "-e", js, str(H / "site/katex/katex.min.js")], input=json.dumps(TEX), capture_output=True, text=True, check=True).stdout)
s = re.sub("\0(\\d+)\0([.,:;]?)", lambda m: f'<span class="keep">{done[int(m[1])]}{m[2]}</span>' if m[2] else done[int(m[1])], s)
s = re.sub(r"(?<=>)[^<]+", lambda m: re.sub(r"(\d) (KB|MB|ms|mm|cm|m|s)\b", r"\1&nbsp;\2", m[0]), s)
assert "{{" not in re.sub(r"<annotation.*?</annotation>", "", s), "placeholder left"
(H / "site/index.html").write_text("<!doctype html>\n<!-- Written by build.py from page.html. Edit page.html. -->" + s[len("<!doctype html>"):])
code = {x: (H / "code/controllers/x2" / x).read_text() for x in FILES}
show = dict(estimate=raw["estimate"], time={k: raw["time"][k] for k in ("steps", "max", "hist")}, types={t: raw["results"]["lafan"][t]["types"] for t in NAMES}, map=cmap["files"])
(H / "site/data.js").write_text("const DATA = " + json.dumps(show, separators=(",", ":")) + ";\nconst CODE = " + json.dumps(code, ensure_ascii=False).replace("</", "<\\/") + ";\n")
words = len(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style|math|span class=\"katex).*?</\1>", " ", s, flags=re.S)).split()); print("built,", words, "words with formulas")
