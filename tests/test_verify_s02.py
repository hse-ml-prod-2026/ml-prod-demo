"""Тесты оркестратора S02 на технических фикстурах; не читают реальный holdout и не запускают Docker."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import pytest

SPEC = importlib.util.spec_from_file_location("verify_s02", Path(__file__).resolve().parents[1] / "scripts/verify-s02.py")
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


def report(candidate="v1"):
    # Искусственный протокол для проверки валидатора, НЕ результат реального S02.
    ids = sorted(v.CHECK_IDS)
    rows = ["all", "short", "long", "south/long"] + [f"fixture-{i}" for i in range(35)]
    n, k = 7200, 1800
    def row(name):
        count, errors = (n,k) if name == "all" else (600,360) if name == "south/long" else (200,20)
        stats = {"n": count, "large_errors": errors, "e5_percent": 100 * errors/count, "mae_min": 4.0}
        return {"slice": name, "candidate": stats, "baseline": deepcopy(stats)}
    checks = [{"id": i, "status": "PASS" if candidate == "v1" or i in ("INV","DIR") else "FAIL"} for i in ids]
    next(c for c in checks if c["id"] == "DIR")["predictions_min"] = [8,14,25] if candidate == "v1" else [24,24,24]
    return {"candidate": candidate, "mode": "holdout", "decision": "ACCEPTED" if candidate == "v1" else "REJECTED",
            "exit_code": 0 if candidate == "v1" else 1, "behavior_transport": "network_http", "checks": checks,
            "slices": [row(i) for i in rows], "fit_days": [1,54], "evaluation_days": [55,72],
            "git_commit": "commit", "holdout_opened": True, "holdout_freeze": {"first_git_commit":"commit"},
            "data_sha256":"fixture", "baseline_sha256":"baseline", "baseline_means_min":{"north":20},
            "policy_sha256":v.POLICY_HASHES["docs/acceptance.yaml"], "cases_sha256":v.POLICY_HASHES["docs/acceptance-cases.json"],
            "uv_lock_sha256":v.POLICY_HASHES["uv.lock"], "model_info":{"model_artifact_sha256":candidate}, "recorded_at_utc":"t1"}


def test_reports_require_expected_semantics():
    assert len(v.validate_report(report(), "v1", "commit")) == 39
    assert len(v.validate_report(report(v.BAD), v.BAD, "commit")) == 39


@pytest.mark.parametrize("key,value", [("exit_code",2),("behavior_transport","asgi_testclient"),
    ("git_commit","wrong"),("holdout_opened",False),("policy_sha256","changed"),("checks",[]),
    ("evaluation_days",[43,54])])
def test_wrong_or_incomplete_report_blocked(key,value):
    r=report(); r[key]=value
    with pytest.raises(RuntimeError):
        v.validate_report(r,"v1","commit")


def test_effect_and_bad_counterexample_required():
    good=report(); row=next(r for r in good["slices"] if r["slice"]=="south/long")
    row["candidate"]["large_errors"]=150
    with pytest.raises(RuntimeError,match="учебный эффект"):
        v.validate_report(good,"v1","commit")
    bad=report(v.BAD); next(c for c in bad["checks"] if c["id"]=="DIR")["predictions_min"]=[8,9,10]
    with pytest.raises(RuntimeError,match="контрпример"):
        v.validate_report(bad,v.BAD,"commit")


def test_repeated_result_and_baseline_consistent():
    good,bad=report(),report(v.BAD)
    repeated=deepcopy(good); repeated["recorded_at_utc"]="t2"
    v.verify_comparison(good,bad,repeated)
    repeated["checks"][0]["status"]="FAIL"
    with pytest.raises(RuntimeError,match="Повтор"):
        v.verify_comparison(good,bad,repeated)
    repeated=deepcopy(good); bad["baseline_sha256"]="different"
    with pytest.raises(RuntimeError,match="baseline_sha256"):
        v.verify_comparison(good,bad,repeated)


def test_acceptance_run_does_not_reuse_stale_file(tmp_path,monkeypatch):
    art=tmp_path/"artifacts"; source=art/"acceptance/holdout-v1.json"; source.parent.mkdir(parents=True)
    source.write_text(json.dumps(report()),encoding="utf-8")
    evidence=tmp_path/"evidence"; evidence.mkdir()
    def fail(*args,**kwargs):
        assert not source.exists()
        raise RuntimeError("actual failure")
    monkeypatch.setattr(v,"ART",art); monkeypatch.setattr(v,"run",fail)
    with pytest.raises(RuntimeError,match="actual failure"):
        v.acceptance_run("v1","holdout",evidence,"first","commit","http://127.0.0.1:8000")
    assert not (evidence/"first.json").exists()


def test_acceptance_run_preserves_failure_report(tmp_path,monkeypatch):
    art=tmp_path/"artifacts"; source=art/"acceptance/holdout-v1.json"; source.parent.mkdir(parents=True)
    evidence=tmp_path/"evidence"; evidence.mkdir()
    def fail(*args,**kwargs):
        source.write_text('{"exit_code":2}',encoding="utf-8")
        raise RuntimeError("actual failure")
    monkeypatch.setattr(v,"ART",art); monkeypatch.setattr(v,"run",fail)
    with pytest.raises(RuntimeError,match="actual failure"):
        v.acceptance_run("v1","holdout",evidence,"first","commit","http://127.0.0.1:8000")
    assert v.read_json(evidence/"first.json")=={"exit_code":2}


def test_requires_explicit_holdout_argument(monkeypatch):
    monkeypatch.setattr(sys,"argv",["verify-s02.py"])
    with pytest.raises(SystemExit) as exc:
        v.main()
    assert exc.value.code==2


def test_environment_failure_never_creates_release_or_opens_holdout(tmp_path,monkeypatch):
    root=tmp_path; out=root/"artifacts/s02-release"; out.mkdir(parents=True)
    (out/"release.json").write_text('{"status":"old"}',encoding="utf-8")
    old=root/"artifacts/s01-release"; old.mkdir(); (old/"release.json").write_text('historic',encoding="utf-8")
    monkeypatch.setattr(v,"ROOT",root); monkeypatch.setattr(v,"OUT",out)
    monkeypatch.setattr(sys,"argv",["verify-s02.py","--holdout"])
    # Invalid prefix prevents any subprocess, data access or Docker startup.
    monkeypatch.setattr(sys,"prefix",str(root/"wrong"))
    def forbidden(*args,**kwargs):
        pytest.fail("Unexpected command")
    monkeypatch.setattr(v,"run",forbidden)
    with pytest.raises(RuntimeError):
        v.main()
    assert not (out/"release.json").exists()
    assert v.read_json(out/"latest-attempt.json")["status"]=="FAIL"
    assert (old/"release.json").read_text()=="historic"
    assert not (root/"artifacts/acceptance/holdout-freeze.json").exists()



def teaching_xml(path, candidate, problem=None):
    suite = ET.Element("testsuite")
    for name, condition in v.TEACHING_CONDITIONS.items():
        if problem == "missing" and name == "test_inv":
            continue
        case = ET.SubElement(suite, "testcase", name=name)
        if problem == "error" and name == "test_mft":
            ET.SubElement(case, "error", message="fixture HTTP error")
        elif problem == "skipped" and name == "test_inv":
            ET.SubElement(case, "skipped", message="fixture skip")
        elif candidate == v.BAD and name not in {"test_inv", "test_dir"}:
            message = "technical failure" if problem == "technical" and name == "test_mft" else f"AssertionError: S02 condition: {condition}"
            ET.SubElement(case, "failure", message=message)
    ET.ElementTree(suite).write(path, encoding="utf-8")


@pytest.mark.parametrize("candidate,counts", [("v1", (8,0)), (v.BAD,(2,6))])
def test_teaching_report_exact_outcomes(tmp_path, candidate, counts):
    p = tmp_path / "teaching.xml"
    teaching_xml(p, candidate)
    r = v.check_teaching_xml(p, candidate)
    assert (r["passed"], r["failed"]) == counts


@pytest.mark.parametrize("problem", ["missing", "error", "skipped", "technical"])
def test_teaching_report_blocks_invalid_execution(tmp_path, problem):
    p = tmp_path / "teaching.xml"
    teaching_xml(p, v.BAD, problem)
    with pytest.raises(RuntimeError):
        v.check_teaching_xml(p, v.BAD)


def test_teaching_report_blocks_unexpected_success(tmp_path):
    p = tmp_path / "teaching.xml"
    teaching_xml(p, "v1")
    with pytest.raises(RuntimeError):
        v.check_teaching_xml(p, v.BAD)


@pytest.mark.parametrize("fail_before_holdout", [False, True])
def test_orchestration_order_and_evidence_on_fixtures(tmp_path, monkeypatch, fail_before_holdout):
    """Simulate the complete sequence, including failure before real data could be opened."""
    from types import SimpleNamespace
    root=tmp_path; art=root/"artifacts"; out=art/"s02-release"
    bad_dir=art/"candidates"/v.BAD; bad_dir.mkdir(parents=True)
    manifest={"dataset_version":"fixture"}
    for directory, name in ((art,"v1"),(bad_dir,v.BAD)):
        (directory/"model.joblib").write_bytes(name.encode())
        (directory/"build-info.json").write_text(json.dumps({"model_version":name,"data_version":"fixture"}))
    (art/"baseline.json").write_text("{}")
    (root/"data/generated").mkdir(parents=True)
    (root/"data/generated/manifest.json").write_text(json.dumps(manifest))
    (art/"s01-release").mkdir(); (art/"s01-release/release.json").write_text("historical")
    freeze=art/"acceptance/holdout-freeze.json"
    calls=[]
    def run(*args,**kwargs):
        calls.append(tuple(args))
        if args[:2]==("uv","--version"): return "uv 0.13.9"
        if args[:2]==("docker","version"): return "fixture docker"
        return "ok"
    def check(url,variant):
        calls.append(("parity",variant))
        return {"passed":20 if variant=="good" else 6}
    def start(name,image_id,*,mounted=None):
        calls.append(("container",name))
        if fail_before_holdout and mounted is not None: raise RuntimeError("fixture Docker failure")
        return "http://127.0.0.1:8000",{"Image":image_id}
    def hashes(name,directory):
        return {n:v.digest(directory/n) for n in ("model.joblib","build-info.json")}
    def trace(name,url,info,log_path):
        return {"model_input_sha256":name,"eta_min":1 if "parity-bug" in name else 2}
    def acceptance(candidate,mode,evidence,label,commit,url=None):
        calls.append(("acceptance",mode,candidate))
        if mode=="preflight": return {"train_only_rows_sha256":"train"}
        assert len([c for c in calls if c[0]=="parity"])==3
        freeze.parent.mkdir(exist_ok=True); freeze.write_text('{"first_git_commit":"commit"}')
        r=report(candidate); r["build_info_sha256"]=v.digest((art if candidate=="v1" else bad_dir)/"build-info.json")
        r["model_info"]["model_artifact_sha256"]=v.digest((art if candidate=="v1" else bad_dir)/"model.joblib")
        return r
    def teaching(candidate,url,evidence):
        assert [c[2] for c in calls if c[:2]==("acceptance","holdout")]==["v1",v.BAD,"v1"]
        calls.append(("teaching",candidate))
        p=evidence/(candidate+"-teaching.xml"); teaching_xml(p,candidate)
        return v.check_teaching_xml(p,candidate)
    helper=SimpleNamespace(verify_audit=lambda:{"uv":"uv 0.13.9","python":sys.version.split()[0]},
                           inspect_image=lambda tag:{"image_id":tag}, check=check)
    for k,value in {"ROOT":root,"ART":art,"OUT":out,"S01_HASHES":{},"clean_commit":lambda:"commit",
                    "s01_helpers":lambda:helper,"run":run,"start_container":start,"verify_container_artifact":hashes,
                    "verify_trace":trace,"acceptance_run":acceptance,"teaching_run":teaching}.items():
        monkeypatch.setattr(v,k,value)
    monkeypatch.setattr(sys,"argv",["verify-s02.py","--holdout"])
    monkeypatch.setattr(sys,"prefix",str(root/".venv"))
    monkeypatch.setattr(v.subprocess,"run",lambda *args,**kwargs: SimpleNamespace(stdout="",returncode=0))
    if fail_before_holdout:
        with pytest.raises(RuntimeError,match="fixture Docker failure"):
            v.main()
        assert not freeze.exists() and not (out/"release.json").exists()
        assert v.read_json(out/"latest-attempt.json")["stage"]=="containers_and_s01_parity"
    else:
        v.main()
        result=v.read_json(out/"release.json")
        assert result["status"]=="PASS" and result["stage"]=="complete"
        assert result["teaching_example"]["v1"]["passed"]==8
        assert result["teaching_example"]["no_distance"]["failed"]==6
        assert [c[1] for c in calls if c[0]=="teaching"]==["v1",v.BAD]
        assert [c[2] for c in calls if c[:2]==("acceptance","holdout")]==["v1",v.BAD,"v1"]
        assert (root/result["run_dir"]/"v1/model.joblib").read_bytes()==b"v1"
    assert (art/"s01-release/release.json").read_text()=="historical"
