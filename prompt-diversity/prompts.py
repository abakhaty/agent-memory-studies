"""Fixed templates. Only the training strings enter a weight update."""

CITIES = ("London", "Paris", "Tokyo", "Rome")
REPOS = "Cedar Maple Birch Coral Raven Falcon Willow Ash Finch Mist Stone Ember Wolf Pearl Tiger River".split()
TRAIN = (
    "Please run the {r} build in",
    "The city assigned to {r} is",
    "CI jobs for {r} go to",
    "Where does {r} run? In",
    "For {r}, send CI to",
    "Destination city for repository {r}:",
    "All {r} tests take place in",
    "CI site for project {r}:",
    "Route {r} to the center in",
    "The runner for {r} lives in",
    "Location of the {r} worker:",
    "Tests on {r} are hosted in",
    "The next {r} build goes to",
    "Job site selected for {r}:",
    "Repository {r}, build site =",
    "Where is {r} built? In",
)
TEST = (
    ("queue", "Queue a fresh {j} for {r}. Dispatch it to"),
    ("form", "Work order\nRepo: {r}\nTask: {j}\nCity:"),
    ("question", "In which city should I start a {j} for {r}?"),
    ("handoff", "I need a {j} on {r}. Give me the city name only.\n"),
    ("incident", "After a failure in {r}, retry its {j} at the usual site in"),
    ("ticket", "[{r}] {j} | assigned city |"),
    ("memo", "The team looking after {r} expects the {j} to happen in"),
    ("machine", "Allocate a machine for {r}'s {j}. Its city should be"),
    ("short", "{r} / {j} / city ="),
    ("log", "Our log shows the {j} of {r} was executed in"),
)
JOBS = ("link check", "release audit", "package test", "debug build", "coverage check",
        "version check", "code review", "binary build", "unit scan", "regression test")
assert len(TRAIN)==16 and len(TEST)==10

SHORT = (
    "All builds for {r} run in",
    "Launch the build of {r} in",
    "The correct destination for {r} is",
    "Workspace for {r}, city:",
    "Send the pipeline for {r} to",
    "Test {r} at our site in",
    "Build server assigned to {r}:",
    "Compute location for repo {r}:",
    "The host of {r} operates in",
    "Pick a site for {r}:",
)

def prompt(i, t, m=-1):
    r = REPOS[i]
    if t < 16:
        assert m == -1
        return TRAIN[t].format(r=r)
    family = t - 16
    stem = SHORT[family-10].format(r=r) if family>=10 else TEST[family][1].format(r=r, j=JOBS[(i + family) % 10])
    record = "" if m < 0 else f"Repository {r}. All CI jobs for {r} must run in {CITIES[m]}.\n"
    return record + stem

def prompts():
    for t in range(36):
        for i in range(16):
            for m in ((-1,) if t<16 else (-1,0,1,2,3)):
                yield (i,t,m),prompt(i,t,m)
