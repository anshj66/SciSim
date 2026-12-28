"""Tool payloads, the local server and the command line."""

import base64
import http.client
import io
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from scisim import cli
from scisim.app.server import STATIC, make_server
from scisim.app.tools import LABS, all_tools
from scisim.core.results import clean_json

TOOLS = all_tools()
SLOW = {
    "pinn",
    "estimation",
    "identification",
    "speed",
    "work-precision",
    "regions",
    "poincare",
    "flow-diagram",
    "magnets",
    "validation",
}
PANELS = {"line", "heatmap", "movie", "moving", "table", "scene", "space", "phase", "states", "report"}


def default_request(tool, preset=None):
    d = tool.describe()
    preset = preset or {}
    req = {"params": {p["name"]: p["default"] for p in d["params"]} | preset.get("params", {})}
    if d["ode"]:
        o = d["ode"]
        req["state"] = {s["name"]: s["default"] for s in o["states"]} | preset.get("state", {})
        req["solver"] = {
            "id": preset.get("solver") or o["default_solver"],
            "dt": preset.get("dt") or o["dt"],
            "t_end": preset.get("t_end") or o["t_end"],
            "rtol": 1e-8,
            "atol": 1e-10,
        }
    return req


def decode(node):
    raw = np.frombuffer(base64.b64decode(node["b64"]), dtype="<f4" if node["dtype"] == "f4" else "u1")
    return raw.reshape(node["shape"])


def check_payload(r):
    """What the browser relies on."""
    json.dumps(clean_json({k: v for k, v in r.items() if k != "_result"}), allow_nan=False)
    frames = r["clock"]["shape"][0] if r["clock"] else None
    for p in r["panels"]:
        assert p["type"] in PANELS and p["title"]
        if p["type"] == "line":
            assert p["xlabel"] and p["ylabel"] and p["series"]
            for s in p["series"]:
                x, y = decode(s["x"]), decode(s["y"])
                assert x.shape == y.shape and x.ndim == 1
                assert np.isfinite(y).any() or y.size == 0, (p["title"], s["name"])
        elif p["type"] == "heatmap":
            assert p["z"]["shape"] == [p["x"]["shape"][0], p["y"]["shape"][0]] and p["high"] > p["low"]
        elif p["type"] == "movie":
            assert p["frames"]["shape"][0] == frames
        elif p["type"] == "moving":
            assert all(s["frames"]["shape"] == [frames, p["x"]["shape"][0]] for s in p["series"])
        elif p["type"] == "scene":
            assert p["points"]["shape"][2] == frames
        elif p["type"] == "table":
            assert p["rows"] and all(len(row) == len(p["columns"]) for row in p["rows"]), p["title"]
    for t in r["trust"] or []:
        assert decode(t["values"]).shape == (frames,) and np.nanmin(decode(t["values"])) >= 0
    assert all(isinstance(m["value"], str) for m in r["metrics"])


def test_catalog_is_complete():
    labs = {k for k, _ in LABS}
    for t in TOOLS.values():
        d = t.describe()
        json.dumps(clean_json(d), allow_nan=False)
        assert d["title"] and d["summary"] and d["lab"] in labs
        if d["lab"] in ("mechanics", "nonlinear", "electromagnetism", "quantum", "relativity"):
            assert d["equations"] and d["derivation"] and d["assumptions"] and d["limits"] and d["regime"], t.id
        if d["lab"] == "machine learning":
            assert d["equations"] and d["assumptions"] and d["limits"] and d["references"], t.id
        for p in d["params"]:
            assert p["kind"] in ("float", "int", "bool", "choice", "text")
            for key in p["when"] or {}:
                assert key in {q["name"] for q in d["params"]}


@pytest.mark.parametrize(
    "tid", [pytest.param(t, marks=pytest.mark.slow) if t in SLOW else t for t in TOOLS if TOOLS[t].lab != "research"]
)
def test_tool_runs_with_its_defaults(tid):
    seen = []
    r = TOOLS[tid].execute(default_request(TOOLS[tid]), lambda f, *a, **k: seen.append(f))
    check_payload(r)
    assert all(-1e-9 <= f <= 1 + 1e-9 for f in seen)


@pytest.mark.slow
@pytest.mark.parametrize("tid", [t for t in TOOLS if TOOLS[t].describe()["presets"] and t not in SLOW])
def test_tool_presets(tid):
    for preset in TOOLS[tid].describe()["presets"].values():
        check_payload(TOOLS[tid].execute(default_request(TOOLS[tid], preset)))


@pytest.mark.slow
@pytest.mark.parametrize("tid", ["simple-pendulum", "lorenz", "kepler", "schwarzschild-orbit"])
def test_analyses(tid):
    tool = TOOLS[tid]
    for a in tool.describe()["ode"]["analyses"]:
        check_payload(tool.execute(default_request(tool) | {"analysis": a["id"]}))


def test_displayed_curves_are_the_simulation(rng):
    """The arrays sent to the browser are the engine's own numbers."""
    from scisim import simulate
    from scisim.catalog import get_system

    req = default_request(TOOLS["kepler"])
    r = TOOLS["kepler"].execute(req)
    s = req["solver"]
    direct = simulate(get_system("kepler"), req["state"], t_end=s["t_end"], dt=s["dt"], solver=s["id"], samples=1500)
    shown = decode(r["states"]["values"])
    keep = np.unique(np.linspace(0, direct.t.size - 1, min(direct.t.size, 1500)).astype(int))
    np.testing.assert_allclose(shown, direct.y[:, keep].astype("f4"), rtol=1e-6)


# -- server --------------------------------------------------------------------------------------


@pytest.mark.parametrize("potential, first", [("infinite", 1), ("finite", 0), ("harmonic", 0)])
def test_states_are_numbered_the_same_way_everywhere(potential, first):
    chart, energies, methods = TOOLS["eigenstates"].execute({"params": {"potential": potential}})["panels"]
    numbers = [int(row[0]) for row in energies["rows"]]
    assert numbers == list(range(first, first + len(numbers)))
    assert [c["name"] for c in chart["series"][1:]] == [f"n = {n}" for n in numbers]
    assert methods["columns"][1:] == [f"State {n}" for n in numbers[:4]]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    srv = make_server(port=0, home=tmp_path_factory.mktemp("home"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.RequestHandlerClass.app.jobs.shutdown()
    srv.shutdown()
    srv.server_close()


def call(srv, method, path, body=None, headers=None, raw=False):
    con = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=60)
    h = {"X-SciSim": "1"} | (headers or {})
    con.request(method, path, None if body is None else body if isinstance(body, (bytes, str)) else json.dumps(body), h)
    res = con.getresponse()
    data = res.read()
    con.close()
    return (res.status, res, data) if raw else (res.status, json.loads(data))


def finish(srv, job, limit=60):
    end = time.time() + limit
    while job["state"] in ("queued", "running") and time.time() < end:
        time.sleep(0.05)
        _, job = call(srv, "GET", f"/api/jobs/{job['id']}")
    return job


def test_pages_and_files(server):
    for path in (
        "/",
        "/static/app.js",
        "/static/panels.js",
        "/static/style.css",
        "/static/vendor/katex/katex.min.js",
        "/vendor/plotly.min.js",
    ):
        status, res, data = call(server, "GET", path, raw=True)
        assert status == 200 and data and res.getheader("X-Content-Type-Options") == "nosniff", path
    status, catalog = call(server, "GET", "/api/catalog")
    assert status == 200 and sum(len(lab["tools"]) for lab in catalog["labs"]) == len(TOOLS)


def test_page_needs_no_internet():
    """Everything the page loads comes from this computer."""
    for path in STATIC.glob("*.*"):
        text = path.read_text(encoding="utf-8")
        links = [u for u in re.findall(r"https?://[^\s\"'`)]+", text) if not u.startswith("http://www.w3.org/")]
        assert not links, (path.name, links)


def test_run_and_export(server, tmp_path):
    status, job = call(server, "POST", "/api/run", {"tool": "kepler", **default_request(TOOLS["kepler"])})
    assert status == 200
    job = finish(server, job)
    assert job["state"] == "done" and job["result"]["panels"]
    _, res, data = call(server, "GET", f"/api/jobs/{job['id']}/export?format=csv", raw=True)
    table = np.genfromtxt(io.StringIO(data.decode()), delimiter=",", names=True)
    assert len(table) > 1000 and "attachment" in res.getheader("Content-Disposition")
    _, _, data = call(server, "GET", f"/api/jobs/{job['id']}/export?format=npz", raw=True)
    assert np.load(io.BytesIO(data))["y"].shape[0] == 4
    status, out = call(server, "GET", f"/api/jobs/{job['id']}/export?format=exe")
    assert status == 400


@pytest.mark.parametrize("fmt", ["csv", "json", "npz"])
def test_export_of_a_field(server, fmt):
    _, job = call(server, "POST", "/api/run", {"tool": "diffraction", **default_request(TOOLS["diffraction"])})
    job = finish(server, job)
    status, _, data = call(server, "GET", f"/api/jobs/{job['id']}/export?format={fmt}", raw=True)
    assert status == 200 and len(data) > 1000
    if fmt == "json":
        assert json.loads(data)["panels"]
    if fmt == "npz":
        assert len(np.load(io.BytesIO(data)).files) > 3


@pytest.mark.parametrize(
    "change,message",
    [
        ({"params": {"mu": -5}}, "below the minimum"),
        ({"solver": {"id": "verlet", "dt": 0, "t_end": 1}}, "positive"),
        ({"solver": {"id": "nothing", "dt": 0.1, "t_end": 1}}, "unknown"),
        ({"state": {"x": 0, "y": 0, "vx": 0, "vy": 0}}, "singular"),
    ],
)
def test_invalid_input_gives_a_readable_message(server, change, message):
    _, job = call(server, "POST", "/api/run", {"tool": "kepler", **default_request(TOOLS["kepler"]), **change})
    job = finish(server, job)
    assert job["state"] == "failed" and message in job["error"] and "internal" not in job["error"]


def test_cancel(server):
    req = default_request(TOOLS["study-a"])
    _, job = call(server, "POST", "/api/run", {"tool": "study-a", **req})
    call(server, "POST", f"/api/jobs/{job['id']}/cancel", {})
    assert finish(server, job)["state"] == "cancelled"


def test_experiments(server):
    summary = {"metrics": [{"label": "Energy", "value": "1"}]}
    status, e = call(
        server,
        "POST",
        "/api/experiments",
        {"name": "Test ü", "note": "n", "tool": "kepler", "request": {"params": {"mu": 1}}, "summary": summary},
    )
    assert status == 201
    assert [x["name"] for x in call(server, "GET", "/api/experiments")[1]] == ["Test ü"]
    assert call(server, "GET", f"/api/experiments/{e['id']}")[1]["request"] == {"params": {"mu": 1}}
    assert call(server, "DELETE", f"/api/experiments/{e['id']}", {})[0] == 200
    assert call(server, "GET", f"/api/experiments/{e['id']}")[0] == 404
    assert call(server, "POST", "/api/experiments", {"name": " ", "tool": "kepler"})[0] == 400


@pytest.mark.parametrize(
    "path",
    [
        "/static/../server.py",
        "/static/%2e%2e/server.py",
        "/static/..%2f..%2fcli.py",
        "/reports/shipped/../../pyproject.toml",
        "/reports/user/../experiments/x.json",
        "/api/experiments/..%2f..%2fetc",
        "/api/experiments/20260101-000000-zzzzzz",
        "/etc/passwd",
        "/static//etc/passwd",
    ],
)
def test_no_file_outside_the_allowed_folders(server, path):
    status, _, data = call(server, "GET", path, raw=True)
    assert status == 404 and b"error" in data


def test_requests_from_other_websites_are_refused(server):
    assert call(server, "GET", "/api/catalog", headers={"Host": "evil.example"})[0] == 403
    assert call(server, "POST", "/api/run", {"tool": "kepler"}, headers={"X-SciSim": "0"})[0] == 403
    assert call(server, "POST", "/api/run", {"tool": "kepler"}, headers={"Host": "localhost.evil.example"})[0] == 403
    assert call(server, "DELETE", "/api/experiments/20260101-000000-abcdef", {}, headers={"X-SciSim": ""})[0] == 403


def test_host_patterns(tmp_path):
    from scisim.app.server import Handler, HttpError

    def allowed(host, *patterns):
        h = Handler.__new__(Handler)
        h.headers, h.allowed_hosts = {"Host": host}, patterns
        try:
            h._check_host()
            return True
        except HttpError:
            return False

    assert (
        allowed("[::1]:8765", "[::1]")
        and allowed("LOCALHOST:1", "localhost")
        and allowed("a.example.org", "*.example.org")
    )
    assert (
        not allowed("1", "[::1]") and not allowed("example.org.evil", "*.example.org") and not allowed("", "localhost")
    )


def test_refused_request_does_not_poison_the_connection(server):
    """The unread body of a refused POST must not be parsed as the next request."""
    con = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    con.request("POST", "/api/run", b"GET /api/experiments HTTP/1.1\r\nHost: localhost\r\n\r\n")
    res = con.getresponse()
    assert res.status == 403 and res.getheader("Connection") == "close"
    res.read()
    con.request("GET", "/api/health")
    assert json.loads(con.getresponse().read())["ok"]
    con.close()


def test_malformed_requests(server):
    assert call(server, "POST", "/api/run", "{not json")[0] == 400
    assert call(server, "POST", "/api/run", "[1]")[0] == 400
    assert call(server, "POST", "/api/run", {"tool": "no-such"})[0] == 404
    assert call(server, "GET", "/api/jobs/none")[0] == 404
    assert call(server, "POST", "/api/run", "x" * 1_100_000)[0] == 413
    assert call(server, "GET", "/nothing")[0] == 404


def test_formula_cannot_run_code(server):
    req = default_request(TOOLS["eigenstates"])
    req["params"] |= {"potential": "custom", "formula": "__import__('os').getcwd()"}
    _, job = call(server, "POST", "/api/run", {"tool": "eigenstates", **req})
    job = finish(server, job)
    assert job["state"] == "failed" and "not allowed" in job["error"]


def test_read_only_server(tmp_path):
    srv = make_server(port=0, home=tmp_path, read_only=True, allow_hosts=("*.example.org",))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert call(srv, "GET", "/api/health", headers={"Host": "demo.example.org"})[0] == 200
        assert call(srv, "POST", "/api/experiments", {"name": "x", "tool": "kepler"})[0] == 403
        assert call(srv, "POST", "/api/run", {"tool": "study-a"})[0] == 403
        assert not list(Path(tmp_path).rglob("*.json"))
    finally:
        srv.shutdown()
        srv.server_close()


# -- command line -----------------------------------------------------------------------------------


def test_cli_run(tmp_path, capsys):
    out = tmp_path / "k.csv"
    assert (
        cli.main(
            [
                "run",
                "kepler",
                "-s",
                "x=0.5",
                "-s",
                "vy=10.88",
                "--solver",
                "yoshida4",
                "--dt",
                "0.001",
                "--time",
                "1",
                "-o",
                str(out),
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "completed" in text and "global error" in text and out.is_file()


def test_cli_interactive_page(tmp_path, capsys):
    """An .html output is one page that needs no other file."""
    out = tmp_path / "lorenz.html"
    assert cli.main(["run", "lorenz", "--time", "5", "-o", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    figures = re.findall(r'<div id="[^"]+" class="plotly-graph-div"', text)
    assert len(figures) == 4 and '"type":"scatter3d"' in text
    assert not re.findall(r"<(?:script|link)[^>]+(?:src|href)=", text)


@pytest.mark.parametrize(
    "args",
    [
        ["run", "nothing"],
        ["run", "kepler", "-p", "mass=1"],
        ["run", "double-pendulum", "--solver", "verlet"],
        ["validate", "--lab", "nothing"],
    ],
)
def test_cli_errors_are_short(args, capsys):
    assert cli.main(args) == 2
    err = capsys.readouterr().err
    assert err.startswith("Error:") and "Traceback" not in err


def test_cli_reader_may_stop_early():
    """``python -m scisim solvers lorenz | head -1`` ends without a traceback."""
    command = [sys.executable, "-m", "scisim", "solvers", "lorenz"]
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=Path(__file__).parents[1])
    p.stdout.close()
    assert p.stderr.read() == b""
    p.stderr.close()
    assert p.wait(timeout=60) == 1


def test_cli_folder_that_cannot_be_written(tmp_path, capsys):
    (tmp_path / "file").write_text("not a folder")
    assert cli.main(["run", "kepler", "--time", "1", "-o", str(tmp_path / "file" / "run.csv")]) == 2
    assert capsys.readouterr().err.startswith("Error:")


def test_cli_lists(capsys):
    assert cli.main(["list"]) == 0 and "lorenz" in capsys.readouterr().out
    assert cli.main(["solvers", "kepler"]) == 0 and "recommended" in capsys.readouterr().out
