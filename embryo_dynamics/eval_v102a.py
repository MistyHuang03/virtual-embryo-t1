"""Independent, hash-sealed v1.0.2a experiment. Run stages in order from code/."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import sys
import unittest
from unittest.mock import patch

from virtual_embryo.runtime import single_thread_environment
single_thread_environment()
import anndata as ad
import h5py
import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from encoder_decoder_v1._selection import coarse_label
from embryo_dynamics.evaluate import sliced_wasserstein2
from embryo_dynamics.expression_transport import write_transfer_h5ad
from embryo_dynamics.metrics import T1Scorer, aggregate
from embryo_dynamics.metrics.__main__ import read_expression
from embryo_dynamics.metrics.t1 import T1_WEIGHTS
from embryo_dynamics.output_ablation_v101 import support_and_sum
from embryo_dynamics.predict import predict
from embryo_dynamics.real_t1 import CODE, checksum
from embryo_dynamics.t1_baselines import _new_run
from embryo_dynamics.train import load_checkpoint
from virtual_embryo.calibration import Calibration, calibrate
from virtual_embryo.expression import recover_expression
from virtual_embryo.release import ASSETS, DEFAULT_SOURCE, _manifest, load_model, load_reference

RUNS = CODE / "runs"
EARLY = RUNS / "v1.0.1-stage2-sde-01"
OLD = RUNS / "v1.0.0-e105-sampled-decoder-01"
ABLATION = RUNS / "v1.0.1-output-ablation-01"
BASE = RUNS / "v0.8.7-ebc-eval"
OUT = RUNS / "v1.0.2a-eval"
TEST_FILE = CODE / "tests/v1/test_eval_v102a.py"
TARGET = DEFAULT_SOURCE.with_name("E10.5_RNA.h5ad")
VALIDATION = ASSETS / "validation"
TRAINS, SEEDS = (31, 53, 79), (17, 29, 43)
BATCHES = ("eval1", "eval2", "eval3")
ALPHAS = {"alpha100": 1., "alpha075": .75}
MODES = ("sampled", "transfer")
PINS = {
    31: "97891db3d2f5d8cfe79225d504d79b9e93b0662a1f2ac6e95765412a1625d66d",
    53: "14933080e4440ec515dc64d75161e5e463ff1c4eb448230fa5a15b30107b3669",
    79: "98e5b6e31dfe75cdc3efaa59a60a57cbcebdac70d05aa8f7abbf34c9717bebb7",
}
SCORES_PIN = "366a8579b0cdc06eac4ffcfaa75a426ab4a733d481260dce2391b9b62fae142d"
CONFIG = dict(dissipative_center_mode="moving", dissipative_kappa=.02, learning_rate=.0003,
              freeze_dissipative_factor=True, proxy_mode="uot_progenitor", source_type_first_day=True)
HEALTH_RULES = dict(ess=600., cap=.4, retention=.4, regular_cutoff=.005,
                    regular_mass=.001, rare_abs=.00005, rare_vs_old=.25)
SCORE_RULES = dict(eval23=55.00892, all=55.19720, copy_score=50., shift_score=47.76,
                   shift=dict(de_score=-.2320, de_direction=.1011, mmd_u=.08082, variogram=.008888),
                   copy=dict(de_direction=0., mmd_u=.08798, variogram=.005726), tie=.10)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def put(path, content):
    """Exclusive atomic publication, with idempotent byte-identical replay."""
    path = Path(path)
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        check(path.read_bytes() == content.encode(), f"Refusing to replace evidence: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        tmp.write(content.encode())
    try:
        os.link(name, path)
    finally:
        name.unlink()


def verify(path, expected):
    check(checksum(path) == expected, f"SHA-256 mismatch: {path}")


def array_sha(array):
    a = np.ascontiguousarray(array)
    h = sha256(f"{a.dtype.str}/{a.shape}/".encode())
    h.update(a.tobytes())
    return h.hexdigest()


class DataGuard:
    """Audit the project observation files, including h5py's low-level native opener."""
    def __init__(self):
        self.target_open = False
        self.opened = set()
        self.blocked = set()

    def inspect(self, value):
        if not isinstance(value, (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(value))
        if path.suffix not in (".h5ad", ".npz") or "data" not in path.parts:
            return
        path = path.resolve()
        if DEFAULT_SOURCE.parent not in path.parents:
            return
        if path.name.startswith("E12.5") or (path.name.startswith("E10.5") and not self.target_open):
            self.blocked.add(str(path))
            raise PermissionError(f"Unopened observation stage: {path}")
        self.opened.add(str(path.relative_to(CODE)))

    def run(self, action):
        native = h5py.h5f.open

        def open_hdf(name, *args, **kwargs):
            self.inspect(name)
            return native(name, *args, **kwargs)

        def audit(event, args):
            if event == "open":
                self.inspect(args[0])

        sys.addaudithook(audit)
        with patch.object(h5py.h5f, "open", open_hdf):
            return action(self)


def jobs():
    return [dict(id=f"{arm}-t{train}-s{seed}", arm=arm, train=train, seed=seed, alpha=alpha)
            for train in TRAINS for arm, alpha in ALPHAS.items() for seed in SEEDS]


def checkpoint(train):
    return EARLY / f"formal-{train}/growth/dynamics.pt"


def all_tests(out):
    suites = (("legacy", CODE / "tests"), ("v1", CODE / "tests/v1"))
    result = {}
    for name, folder in suites:
        stream = io.StringIO()
        suite = unittest.TestLoader().discover(str(folder))
        tested = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        log = stream.getvalue()
        put(out / f"tests-{name}.log", log)
        result[name] = dict(count=tested.testsRun, passed=tested.wasSuccessful(), skipped=len(tested.skipped),
                            log_sha256=checksum(out / f"tests-{name}.log"))
        if name == "v1":
            added = [line for line in log.splitlines() if "(test_eval_v102a." in line and " ... ok" in line]
            result["new_health_tests"] = len(added)
            result["release_replays"] = 6 if any("test_all_six_published_checkpoints_match_prechange_reference" in line
                                                 and " ... ok" in line for line in log.splitlines()) else 0
    return result


def preflight(out, guard):
    out.mkdir(parents=True, exist_ok=True)
    evidence = dict(passed=False, files={}, configuration=CONFIG, python=platform.python_version())
    files = evidence["files"]

    def pin(path, expected):
        verify(path, expected)
        files[str(path.relative_to(CODE))] = expected

    try:
        check(sys.version_info[:2] == (3, 10), "Registered Python 3.10 required")
        audit = read(EARLY / "model-audit.json")
        decision = read(EARLY / "decision.json")
        check(decision["status"] == "stopped_before_seal" and decision["new_candidate_E10_scores"] == 0,
              "Independent predecessor closure differs")
        check(audit["status"] == "formal-qualified" and audit["gamma"] == 0., "Missing early qualification")
        for name, digest in decision["files"].items():
            pin(CODE / name, digest)
        for name, digest in read(EARLY / "protocol.json")["source_sha256"].items():
            pin(CODE / name, digest)
        pin(ABLATION / "scores.json", SCORES_PIN)
        manifest = _manifest()
        pin(DEFAULT_SOURCE, manifest["reference_h5ad_sha256"])
        pin(ASSETS / "reference.npz", manifest["reference_npz_sha256"])
        for name, digest in manifest["validation"]["files"].items():
            pin(VALIDATION / name, digest)
        with np.load(ASSETS / "reference.npz") as reference:
            np.testing.assert_array_equal(reference["rows"], np.load(VALIDATION / "reference_rows.npy"))
        for batch in BATCHES:
            truth, top = [np.load(VALIDATION / f"{batch}-{part}_rows.npy") for part in ("truth", "ceiling")]
            check(len(truth) == len(top) == len(np.unique(truth)) == len(np.unique(top)) == 1249
                  and not len(np.intersect1d(truth, top)), f"Invalid fixed split {batch}")
        for train in TRAINS:
            path = checkpoint(train)
            pin(path, PINS[train])
            arm = audit["formal"][str(train)]["arms"]["growth"]
            check(arm["checkpoint_sha256"] == PINS[train] and arm["formal_latent_passed"], "Early record differs")
            config = read(path.parent / "config.json")
            m = load_checkpoint(path)
            check(all(config[k] == value == getattr(m.config, k) for k, value in CONFIG.items())
                  and m.config.seed == train and m.growth is not None, f"Incorrect checkpoint config: {train}")
            for arm_name in ("zero", "growth"):
                entry = manifest["branches"][f"{train}-{arm_name}"]
                for name, key in (("prior.pt", "prior"), ("fit.json", "fit")):
                    pin(ASSETS / f"{train}-{arm_name}" / name, entry[key])
            for extra in (path.parent / "config.json", EARLY / f"formal-{train}/calibration.json"):
                files[str(extra.relative_to(CODE))] = checksum(extra)
        for path in (ASSETS / "manifest.json", EARLY / "decision.json", TEST_FILE,
                     CODE / "encoder_decoder_v1/model/model.npz"):
            files[str(path.relative_to(CODE))] = checksum(path)
        result = evidence["tests"] = all_tests(out)
        check(result["legacy"]["passed"] and result["v1"]["passed"] and result["legacy"]["count"] == 154
              and result["v1"]["count"] == 14 + result["new_health_tests"] and result["new_health_tests"] >= 6
              and result["release_replays"] == 6 and not (result["legacy"]["skipped"] or result["v1"]["skipped"]),
              f"Tests or bitwise replays failed: {result}")
        evidence["passed"] = True
    except Exception as exc:
        evidence["failure"] = repr(exc)
        raise
    finally:
        evidence["raw_data_opened"] = sorted(guard.opened)
        evidence["blocked"] = sorted(guard.blocked)
        put(out / "preflight.json", evidence)


def health_gates(source_mass, source_weighted, endpoint_soft, old_soft, ess):
    """Apply the abundance tiers to observed types only. Bounds are inclusive."""
    r = HEALTH_RULES
    gates = {"ess": bool(np.isfinite(ess) and ess >= r["ess"])}
    by_type = {}
    for k in np.flatnonzero(source_mass > 0):
        m, w, soft, old = map(float, (source_mass[k], source_weighted[k], endpoint_soft[k], old_soft[k]))
        regular = m >= r["regular_cutoff"]
        tests = dict(source_cap=np.isfinite(w) and w <= r["cap"], soft_cap=np.isfinite(soft) and soft <= r["cap"],
                     retention=w / m >= r["retention"])
        if regular:
            tests.update(source_floor=w >= r["regular_mass"], soft_floor=soft >= r["regular_mass"])
        else:
            tests.update(rare_soft_floor=soft >= r["rare_abs"], rare_vs_release=np.isfinite(old)
                         and old >= 0 and soft >= r["rare_vs_old"] * old)
        by_type[int(k)] = dict(tier="regular" if regular else "ultrarare", source_mass=m, source_weighted=w,
                               retention=w/m, endpoint_soft_weighted=soft, release_endpoint_soft=old,
                               checks={n: bool(v) for n, v in tests.items()}, passed=bool(all(tests.values())))
    gates["all_types"] = all(entry["passed"] for entry in by_type.values())
    return gates, by_type


def endpoint(m, cohort, job):
    children = np.random.SeedSequence(job["seed"]).spawn(3)
    motion = int(children[0].generate_state(1, dtype="uint64")[0])
    prior = predict(m, cohort.snapshot, [2], seed=motion, extrapolate_alpha=job["alpha"])[2]
    return prior, motion


def candidate(m, cohort, job):
    prior, motion = endpoint(m, cohort, job)
    fit = read(EARLY / f"formal-{job['train']}/calibration.json")
    calibration = Calibration(tuple(fit["labels"]), np.array(fit["delta"]), np.array(fit["r0"]), fit["alpha"])
    end = calibrate(cohort.snapshot, prior, calibration, gamma=0.)
    check(torch.equal(end.z, prior.z), "Gamma-zero calibration affected the prior")
    return end, motion


def endpoint_hashes(p):
    return {name: array_sha(getattr(p, name).numpy()) for name in ("z", "weight", "type_probs")}


def health(out, guard):
    pre = read(out / "preflight.json")
    check(pre["passed"], "Preflight did not pass")
    for name, digest in pre["files"].items():
        verify(CODE / name, digest)
    cohort = load_reference(load_model())
    source = cohort.snapshot
    vocab = source.type_vocab
    labels = source.cell_type.numpy()
    counts = np.bincount(labels, minlength=len(vocab))
    fraction = counts / len(labels)
    check(source.z.shape == (1706, 30) and np.count_nonzero(counts) == 21
          and (fraction >= HEALTH_RULES["regular_cutoff"]).sum() == 20, "Wrong starting cohort")
    history = []
    for train in TRAINS:
        moving, released = load_checkpoint(checkpoint(train)), load_model(train).dynamics
        for j in (v for v in jobs() if v["train"] == train):
            end, motion = candidate(moving, cohort, j)
            old, _ = endpoint(released, cohort, j)
            weights, probs = end.weight.numpy(), end.type_probs.numpy()
            mass = np.bincount(labels, weights=weights, minlength=len(vocab))
            soft = weights @ probs
            ess = float(1 / (weights @ weights))
            gates, by_type = health_gates(fraction, mass, soft, (old.weight @ old.type_probs).numpy(), ess)
            for k, entry in by_type.items():
                entry["source_count"] = int(counts[k])
                if entry["tier"] == "ultrarare":
                    mask = labels == k
                    distribution = weights[mask] @ probs[mask] / mass[k]
                    entry["top_readouts_given_source"] = {vocab[i]: float(distribution[i])
                                                           for i in np.argsort(-distribution)[:3]}
            history.append(dict(job=j, inference_seed=motion, ESS=ess, passed=all(gates.values()),
                                gates=gates, types={vocab[k]: entry for k, entry in by_type.items()},
                                array_sha256=endpoint_hashes(end)))
    passed = len(history) == 18 and all(row["passed"] for row in history)
    put(out / "health-v102a.json", dict(passed=passed, rules=HEALTH_RULES, reference_cells=len(labels),
        preflight_sha256=checksum(out / "preflight.json"), source_barcode_sha256=array_sha(cohort.barcodes),
        release_soft_comparator="same alpha, train, motion seed; calibrated coordinates do not change q or w",
        raw_data_opened=sorted(guard.opened), blocked=sorted(guard.blocked), rows=history))
    print("health", sum(row["passed"] for row in history), "/", len(history), flush=True)
    check(passed, "Stop at E9.5 health. See health-v102a.json")


def qc_prediction(path, genes, indices, barcodes):
    data = ad.read_h5ad(path, backed="r")
    try:
        check(data.shape == (1706, 32285) and list(data.var_names) == list(genes), f"Panel or shape mismatch: {path}")
        np.testing.assert_array_equal(data.obs["source_particle_index"].to_numpy(), indices)
        np.testing.assert_array_equal(data.obs["E9.5_source_barcode"].to_numpy(), barcodes[indices])
        matrix = data.X.to_memory()
        check(np.isfinite(matrix.data).all() and (matrix.data >= 0).all(), f"Invalid expression: {path}")
        matrix.eliminate_zeros()
        result = support_and_sum(matrix)
        result["nonzero_fraction"] = matrix.nnz / int(np.prod(matrix.shape))
        result["nonempty_rows"] = int(np.count_nonzero(np.diff(matrix.indptr)))
        check(.06 <= result["nonzero_fraction"] <= .20 and abs(result["median"] - 10000.) <= 1.
              and result["max_relative_error"] < 1e-4, f"CP10K or sparsity failure: {path}, {result}")
        return result
    finally:
        data.file.close()


def latent_summary(end, source):
    z, w = end.z.numpy(), end.weight.numpy()
    labels = source.cell_type.numpy()
    traces = {source.type_vocab[k]: float(z[labels == k].var(axis=0).sum()) for k in np.unique(labels)}
    return dict(total_variance=float(z.var(axis=0).sum()),
                weighted_variance=float(w @ np.square(z - w @ z).sum(axis=1)),
                median_within_source_type_variance=float(np.median(list(traces.values()))),
                within_source_type_variance=traces,
                mean_displacement=float(np.linalg.norm(z - source.z.numpy(), axis=1).mean()),
                ESS=float(1 / (w @ w)))


def phase1_evidence(out):
    pre = read(out / "preflight.json")
    health_record = read(out / "health-v102a.json")
    verify(out / "preflight.json", health_record["preflight_sha256"])
    check(pre["passed"] and health_record["passed"] and health_record["rules"] == HEALTH_RULES
          and not pre["blocked"] and not health_record["blocked"], "Phases 1.1 and 1.2 must pass")
    check([r["job"] for r in health_record["rows"]] == jobs() and all(r["passed"] for r in health_record["rows"]),
          "Incorrect E9.5 health registry")
    for path, digest in pre["files"].items():
        verify(CODE / path, digest)
    return health_record


def recipe_sha():
    # Bind receipts to the exact preflight, health and generation implementation, even on restart.
    return sha256(Path(__file__).read_bytes().split(b"\n# END_FORECAST_CODE\n", 1)[0]).hexdigest()


def generate(out, guard):
    health_record = phase1_evidence(out)
    health_sha = checksum(out / "health-v102a.json")
    recipe = recipe_sha()
    model = load_model()
    cohort = load_reference(model)
    check(array_sha(cohort.barcodes) == health_record["source_barcode_sha256"], "Source order changed")
    history = {r["job"]["id"]: r for r in health_record["rows"]}
    for train in TRAINS:
        moving = load_checkpoint(checkpoint(train))
        for job in (j for j in jobs() if j["train"] == train):
            folder = out / "predictions" / job["id"]
            if not folder.exists():
                end, motion = candidate(moving, cohort, job)
                hashes = endpoint_hashes(end)
                check(hashes == history[job["id"]]["array_sha256"], f"Different E9.5 replay: {job['id']}")
                with _new_run(folder) as tmp:
                    indices = None
                    qc, files = {}, {}
                    for decoder in MODES:
                        _, rr, tr = np.random.SeedSequence(job["seed"]).spawn(3)
                        fit = recover_expression(model.encoder, cohort, end, np.random.default_rng(rr),
                              np.random.default_rng(job["seed"] if decoder == "sampled" else tr),
                              decoder=decoder, cp10k=True)
                        if indices is None:
                            indices = fit.source_indices.copy()
                        np.testing.assert_array_equal(fit.source_indices, indices)
                        path = tmp / decoder / "prediction.h5ad"
                        path.parent.mkdir()
                        write_transfer_h5ad(path, fit, model.encoder.output_genes, cohort.barcodes, "E9.5")
                        del fit
                        qc[decoder] = qc_prediction(path, model.encoder.output_genes, indices, cohort.barcodes)
                        files[str(path.relative_to(tmp))] = checksum(path)
                    path = tmp / "endpoints.npz"
                    np.savez_compressed(path, z=end.z.numpy(), weight=end.weight.numpy(), type_probs=end.type_probs.numpy(),
                                        barcodes=cohort.barcodes, type_vocab=np.asarray(moving.type_vocab), ancestry=indices)
                    with np.load(path) as a:
                        check({k: array_sha(a[k]) for k in hashes} == hashes, "Endpoint file differs from phase 1")
                        np.testing.assert_array_equal(a["barcodes"], cohort.barcodes)
                    files[path.name] = checksum(path)
                    put(tmp / "receipt.json", dict(job=job, motion_seed=motion, health_sha256=health_sha,
                        generation_source_sha256=recipe, array_sha256=hashes, files=files, expression=qc,
                        shared_endpoint={mode: "endpoints.npz" for mode in MODES}, latent=latent_summary(end, cohort.snapshot)))
            saved = read(folder / "receipt.json")
            check(saved["job"] == job and saved["health_sha256"] == health_sha
                  and saved["generation_source_sha256"] == recipe, "Different prediction recipe")
            for name, digest in saved["files"].items():
                verify(folder / name, digest)
            print("paired forecasts", job["id"], flush=True)
    put(out / "generation-opens.json", dict(opened=sorted(guard.opened), blocked=sorted(guard.blocked)))
# END_FORECAST_CODE

def source_fingerprints():
    sources = []
    for package in ("embryo_dynamics", "virtual_embryo", "encoder_decoder_v1"):
        sources.extend((CODE / package).rglob("*.py"))
    sources += [TEST_FILE, ASSETS / "manifest.json", CODE / "encoder_decoder_v1/model/output_genes.txt",
                CODE / "encoder_decoder_v1/model/metadata.json"]
    return {str(p.relative_to(CODE)): checksum(p) for p in sorted(sources)}


def baseline_files():
    files = [ABLATION / n for n in ("scores.json", "fingerprints.json", "reconstruction-qc.json")]
    files += [OLD / "scores/t31-s17.json", BASE / "paired-scores.tsv"]
    for arm in ("copy_last", "pseudobulk_shift"):
        p = BASE / "predictions" / arm / "receipt.json"
        r = read(p)
        verify(CODE / r["job"]["archived"], r["sha256"])
        files.extend((p, CODE / r["job"]["archived"]))
    for train in TRAINS:
        for seed in SEEDS:
            label = f"t{train}-s{seed}"
            saved = read(OLD / label / "run.json")
            p = OLD / label / "endpoints.npz"
            verify(p, saved["files"][p.name])
            s = ABLATION / f"sampled-{label}"
            pred = s / "prediction.h5ad"
            sr = read(s / "run.json")
            verify(pred, sr["files"][pred.name])
            check(sr["files"]["endpoints.npz"] == saved["files"]["endpoints.npz"], "Old endpoints unpaired")
            files.extend((OLD / label / "run.json", p, s / "run.json", pred))
    return {str(p.relative_to(CODE)): checksum(p) for p in files}


def sealed_files(out, records):
    result = {}
    health_rows = {r["job"]["id"]: r for r in records["rows"]}
    for job in jobs():
        folder = out / "predictions" / job["id"]
        receipt = read(folder / "receipt.json")
        check(receipt["job"] == job and receipt["array_sha256"] == health_rows[job["id"]]["array_sha256"]
              and receipt["generation_source_sha256"] == recipe_sha()
              and receipt["health_sha256"] == checksum(out / "health-v102a.json")
              and receipt["shared_endpoint"] == {d: "endpoints.npz" for d in MODES},
              f"Unpaired forecast: {job['id']}")
        check(set(receipt["files"]) == {"endpoints.npz", *(f"{d}/prediction.h5ad" for d in MODES)},
              "Incomplete pair")
        for name, digest in receipt["files"].items():
            verify(folder / name, digest)
            result[str((folder / name).relative_to(out))] = digest
        result[str((folder / "receipt.json").relative_to(out))] = checksum(folder / "receipt.json")
    return result


def seal(out, guard):
    health_record = phase1_evidence(out)
    files = sealed_files(out, health_record)
    audits = read(out / "generation-opens.json")
    check(not audits["blocked"] and "data/E10.5_RNA.h5ad" not in audits["opened"], "Unsealed target access")
    cmd = "VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "
    put(out / "freeze.json", dict(experiment="v1.0.2a", released_version="1.0.0", retrained=False,
        execution_sheet=dict(id="67bb1267-bca2-4e10-8c51-eb57ae61d344",
                             sha256="dc93592fc142aa867cd20b6ec94b877349d1494046db1e8774cb7e77a267ba6d"),
        historical_decision=dict(file=str((EARLY/"decision.json").relative_to(CODE)),
                                 sha256=checksum(EARLY/"decision.json"), status="stopped_before_seal", new_E10_scores=0),
        checkpoint_sha256=PINS, config=CONFIG, gamma=0., health_passed=18, health_rules=HEALTH_RULES,
        health_sha256=checksum(out/"health-v102a.json"), preflight_sha256=checksum(out/"preflight.json"),
        generation_opens_sha256=checksum(out/"generation-opens.json"), jobs=jobs(), main="sampled+CP10K",
        diagnostic="transfer+CP10K", benchmark="v1.0.0 sampled+CP10K", benchmark_rounded=55.20,
        benchmark_comparison="Strictly exceed both the printed cutoff and the unrounded frozen same-output mean.",
        selection=SCORE_RULES, tie_policy="If both eligible: overall, if within <0.10 use eval23; if also <0.10 use lower overall MMD². Same rule for descriptive choice if neither passes.",
        validation=_manifest()["validation"], historical_baselines=baseline_files(), scorer_seed=0,
        split_reporting=["eval1","eval2","eval3","eval23","all"], posthoc_only=True))
    put(out / "seal.json", dict(freeze_sha256=checksum(out/"freeze.json"), prediction_files=files,
        h5ad=36, endpoints=18, code_sha256=source_fingerprints(), python=platform.python_version(),
        generation_source_sha256=recipe_sha(), rng="SeedSequence(output).spawn(3) for motion, resample, transfer. Sampled expression uses output seed.",
        commands=[cmd+f"{sys.executable} -B -m embryo_dynamics.eval_v102a {action} --run NEW_DIRECTORY"
                  for action in ("preflight","health","generate","seal","score","posthoc")]))
    verify_prediction_seal(out)
    print("verified seal", checksum(out/"seal.json"), flush=True)


def verify_prediction_seal(out):
    s, f = read(out/"seal.json"), read(out/"freeze.json")
    verify(out/"freeze.json", s["freeze_sha256"])
    for name in ("preflight","health","generation_opens"):
        path = {"preflight":"preflight.json","health":"health-v102a.json","generation_opens":"generation-opens.json"}[name]
        verify(out/path, f[name+"_sha256"])
    for name, digest in s["code_sha256"].items():
        verify(CODE/name, digest)
    for name, digest in f["historical_baselines"].items():
        verify(CODE/name, digest)
    check(f["jobs"] == jobs() and f["main"] == "sampled+CP10K" and f["selection"] == SCORE_RULES,
          "Different registered candidates or decision rule")
    for name, digest in f["validation"]["files"].items():
        verify(VALIDATION/name, digest)
    files = sealed_files(out, phase1_evidence(out))
    check(files == s["prediction_files"] and sum(n.endswith(".h5ad") for n in files) == s["h5ad"] == 36
          and sum(n.endswith(".npz") for n in files) == s["endpoints"] == 18, "Prediction seal incomplete")
    return f


OLD_MAIN = "v100-sampled-1"
OLD_TRANSFER = "v100-transfer-1"
RECON = "E10.5-reconstruction"
FIELDS = ["score", *T1_WEIGHTS]
GROUPS = {"eval1": BATCHES[:1], "eval2": BATCHES[1:2], "eval3": BATCHES[2:],
          "eval23": BATCHES[1:], "all": BATCHES}
CANDIDATES = [f"{arm}-{mode}" for arm in ALPHAS for mode in MODES]
ORDER = ["copy_last", "pseudobulk_shift", "v100-sampled-0", OLD_TRANSFER, OLD_MAIN, *CANDIDATES, RECON]
DISPLAY = {"copy_last": "copy_last", "pseudobulk_shift": "pseudobulk_shift",
           "v100-sampled-0": "v1.0.0 sampled 默认", OLD_MAIN: "v1.0.0 sampled + CP10K",
           OLD_TRANSFER: "v1.0.0 transfer + CP10K", RECON: "E10.5 原地重建"}
DISPLAY.update({f"{a}-{d}": f"α={v:g} {d} + CP10K" for a, v in ALPHAS.items() for d in MODES})


def old_rows():
    ab = read(ABLATION/"scores.json")
    rows = [dict(batch=r["batch"], arm="v100-"+r["cell"], train=r["train"], seed=r["seed"],
                 **{k:r[k] for k in FIELDS}) for r in ab["rows"] if r["cell"] in ("sampled-1","sampled-0","transfer-1")]
    for batch in BATCHES:
        for seed in SEEDS:
            r = ab["reconstruction"][f"{batch}-s{seed}"]
            rows.append(dict(batch=batch, arm=RECON, train=None, seed=seed, score=r["score"], **r["raw"]))
    with (BASE/"paired-scores.tsv").open() as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if r["arm"] in ("copy_last", "pseudobulk_shift"):
                rows.append(dict(batch=r["batch"], arm=r["arm"], train=None, seed=None, **{k:float(r[k]) for k in FIELDS}))
    return rows


def group_means(rows):
    by_arm = {}
    for arm in ORDER:
        selected = [r for r in rows if r["arm"] == arm]
        n_expected = 3 if arm in ("copy_last","pseudobulk_shift") else 9 if arm == RECON else 27
        check(len(selected) == n_expected, f"Missing or duplicated score rows: {arm}")
        by_arm[arm] = {group:{k:float(np.mean([r[k] for r in selected if r["batch"] in batches])) for k in FIELDS}
                       for group, batches in GROUPS.items()}
    return by_arm


def pair_key(row):
    return row["batch"], row["train"], row["seed"]


def exact_pairs(rows):
    paired = {}
    diffs = {}
    keys = {(b,t,s) for b in BATCHES for t in TRAINS for s in SEEDS}
    for control in (OLD_MAIN, OLD_TRANSFER):
        base = {pair_key(r): r["score"] for r in rows if r["arm"] == control}
        check(set(base) == keys, f"Missing comparison seeds: {control}")
        for arm in CANDIDATES:
            values = {pair_key(r): r["score"]-base[pair_key(r)] for r in rows if r["arm"] == arm}
            check(set(values) == keys, f"Missing strict pairs: {arm}")
            stats = list(values.values())
            paired.setdefault(arm, {})[control] = dict(n=len(stats), positive=sum(v > 0 for v in stats),
                mean=float(np.mean(stats)), min=min(stats), max=max(stats),
                mean_by_train={str(t):float(np.mean([v for (_,train,_),v in values.items() if train==t])) for t in TRAINS})
            for key, value in values.items():
                diffs.setdefault((arm, *key), {})[control] = value
    return paired, diffs


def diagnostics(out, ceiling_var):
    result = {}
    def reduce_entries(entries):
        return {k:float(np.mean([r[k] for r in entries])) if entries[0][k] is not None else None for k in entries[0]}
    def compact(q, v=None, ess=None):
        return dict(nonzero_fraction=q["nnz"]/int(np.prod(q["shape"])), median_expm1_sum=q["median"],
                    total_variance=v, ESS=ess)
    fingerprints = read(ABLATION/"fingerprints.json")
    items = {arm:[] for arm in ORDER}
    for j in jobs():
        r = read(out/"predictions"/j["id"]/"receipt.json")
        for d in MODES:
            items[f"{j['arm']}-{d}"].append(compact(r["expression"][d], r["latent"]["total_variance"], r["latent"]["ESS"]))
    for label, saved in fingerprints.items():
        with np.load(OLD/label/"endpoints.npz") as a:
            v, w = float(a["z"].var(axis=0).sum()), a["weight"]
        for cell in ("sampled-0","sampled-1","transfer-1"):
            items["v100-"+cell].append(compact(saved["paired_expression"][cell], v, float(1/(w@w))))
    for arm in ("copy_last","pseudobulk_shift"):
        entry = read(BASE/"predictions"/arm/"receipt.json")
        data = ad.read_h5ad(CODE/entry["job"]["archived"], backed="r")
        try:
            nnz = 0
            for i in range(0, data.n_obs, 64):
                x = data.X[i:i+64]
                nnz += x.count_nonzero() if sparse.issparse(x) else int(np.count_nonzero(x))
            items[arm].append(compact(dict(shape=data.shape, nnz=nnz, median=entry["median_expm1_sum"])))
        finally:
            data.file.close()
    for entry in read(ABLATION/"reconstruction-qc.json").values():
        items[RECON].append(compact(entry["True"], float(np.mean(list(ceiling_var.values())))))
    for arm in ORDER:
        result[arm] = reduce_entries(items[arm])
    return result


def decide(groups):
    rules = SCORE_RULES
    gates = {}
    for arm in (a+"-sampled" for a in ALPHAS):
        overall, independent = groups[arm]["all"], groups[arm]["eval23"]
        flags = dict(eval23=independent["score"]>max(rules["eval23"],groups[OLD_MAIN]["eval23"]["score"]),
                     overall=overall["score"]>max(rules["all"],groups[OLD_MAIN]["all"]["score"]),
                     score_copy=overall["score"]>rules["copy_score"], score_shift=overall["score"]>rules["shift_score"])
        for control in ("shift","copy"):
            for name, threshold in rules[control].items():
                flags[f"{control}_{name}"] = overall[name]<threshold if name in ("mmd_u","variogram") else overall[name]>threshold
        gates[arm] = flags
    eligible = [arm for arm, flags in gates.items() if all(flags.values())]
    choices = eligible or list(gates)
    leader = choices[0]
    if len(choices) == 2:
        a, b = [groups[k] for k in choices]
        if abs(a["all"]["score"] - b["all"]["score"]) >= rules["tie"]:
            leader = max(choices, key=lambda k:groups[k]["all"]["score"])
        elif abs(a["eval23"]["score"] - b["eval23"]["score"]) >= rules["tie"]:
            leader = max(choices, key=lambda k:groups[k]["eval23"]["score"])
        else:
            leader = min(choices, key=lambda k:groups[k]["all"]["mmd_u"])
    return dict(gates=gates, qualified=eligible, recommended=leader if eligible else None, attribution_arm=leader)


def summary_text(m):
    groups, paired, diag = m["groups"], m["paired"], m["diagnostics"]
    decision = m["decision"]
    arm = decision["attribution_arm"]
    get = lambda g:groups[arm][g]["score"]
    p = paired[arm][OLD_MAIN]
    fmt = lambda x, digits: "—" if x is None else f"{x:.{digits}f}"
    status = (f"按预注册门槛，{DISPLAY[arm]} 胜出。" if decision["recommended"] else
              "两档主候选均未通过全部预注册门槛。")
    margin = 60-get("all")
    target_text = f"距离 60 分还有 {margin:.3f} 分。" if margin > 0 else f"超过 60 分目标 {-margin:.3f} 分。"
    lines = ["# v1.0.2a 移动中心带权 SDE 的 E10.5 盲评", "", status +
        f" {DISPLAY[arm]} 三批均分 **{get('all'):.3f}**，eval2/3 **{get('eval23'):.3f}**。"
        f"与旧版同口径相比，配对均值差 {p['mean']:+.3f}，严格胜出 {p['positive']}/27。"
        + target_text, "",
        "## 三批评分", "",
        "|模型与输出|eval1|eval2|eval3|eval2/3|三批|DES ↑|DCS ↑|MMD² ↓|CSS ↓|非零率|每细胞总量|30 维总方差|ESS|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ORDER:
        v, d = groups[k]["all"], diag[k]
        values = [DISPLAY[k], *(fmt(groups[k][b]["score"],3) for b in GROUPS),
                  *(fmt(v[n],q) for n,q in zip(T1_WEIGHTS,(4,4,5,6))), f"{100*d['nonzero_fraction']:.2f}%",
                  fmt(d["median_expm1_sum"],1), fmt(d["total_variance"],2), fmt(d["ESS"],1)]
        lines.append("|"+"|".join(values)+"|")
    lines.extend(["", "每个预测组有 3 个训练种子和 3 个输出种子。每批先对种子取均值，三批等权。"
        "非零率按全基因面板统计，总量为各预测非空细胞的 expm1 行和中位数再取均值。"
        "潜空间总方差为重采样前 30 个坐标的等权方差之和，ESS 使用增长权重。表达基线无动力学终点，"
        "原地重建给出实测编码方差。原地重建每批只有 3 个独立输出种子。", "",
        "## 27 对逐项比较", "",
        "|候选|同种子旧版对照|均值差|最小|最大|胜出|训练 31|训练 53|训练 79|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for k in CANDIDATES:
        for base in (OLD_MAIN, OLD_TRANSFER):
            r = paired[k][base]
            vals = [DISPLAY[k], DISPLAY[base], *(f"{r[q]:+.3f}" for q in ("mean","min","max")),
                    f"{r['positive']}/27", *(f"{r['mean_by_train'][str(t)]:+.3f}" for t in TRAINS)]
            lines.append("|"+"|".join(vals)+"|")
    lines += ["", "每对固定同一批次、训练种子和输出种子。transfer 仅作解码对照。", "",
              "## 预测终点自检", "",
              "两档各汇总 9 个共用终点。类内列先按 E9.5 来源类型计算方差总量并取中位数，再对种子取均值。", "",
              "|有效时长|30 维总方差|类内方差中位数|平均位移模长|ESS|",
              "|---|---:|---:|---:|---:|"]
    for arm, d in m["endpoint_diagnostics"].items():
        lines.append("|"+"|".join([str(ALPHAS[arm]), *(f"{v:.2f}" for v in d.values())])+"|")
    lines += ["", "## 验收记录", ""]
    for k,g in decision["gates"].items():
        failed = [n for n, ok in g.items() if not ok]
        lines.append(f"- {DISPLAY[k]}，" + ("未通过 " + "、".join(failed) if failed else "所有预注册门槛通过") + "。")
    q = m["qc"]
    lines += [f"- 3 个权重指纹匹配，168 项原测试及 7 项新测试通过，6 个发布模型逐位回放一致。"
              f"18/18 个 E9.5 健康检查通过，36/36 份全基因表达与 18 个共用终点通过封存自验。"
              f"单细胞 CP10K 最大相对误差 {q['max_relative_error']:.3g}，非零率 {100*q['min_density']:.2f}%–{100*q['max_density']:.2f}%。",
              "- 软件发布版本维持 v1.0.0。实验范围截至 E10.5，E12.5 未运行。",
              "", "逐项核验可查 [预测封存](seal.json)、[逐对原始分及差值](paired-scores.tsv)、[评分与门槛](metrics.json) 和 [事后只读归因](posthoc-attribution.md)。"]
    return "\n".join(lines)+"\n"


def verify_score_seal(out):
    seal_record = read(out/"score-seal.json")
    verify(out/"seal.json", seal_record["prediction_seal_sha256"])
    for name, digest in seal_record["files"].items():
        verify(out/name, digest)
    return seal_record


def score(out, guard):
    f = verify_prediction_seal(out)
    seal_sha = checksum(out/"seal.json")
    put(out/"scoring-opening.json", dict(verified_prediction_seal_sha256=seal_sha,
                                      registered_target_sha256=f["validation"]["target_sha256"]))
    guard.target_open = True
    verify(TARGET, f["validation"]["target_sha256"])
    model = load_model()
    genes = list(model.encoder.output_genes)
    reference = read_expression(DEFAULT_SOURCE, genes, VALIDATION/"reference_rows.npy")
    by_batch = {}
    for b in BATCHES:
        path = out/"scored-batches"/f"{b}.json"
        if not path.exists():
            truth = read_expression(TARGET,genes,VALIDATION/f"{b}-truth_rows.npy")
            ceiling = read_expression(TARGET,genes,VALIDATION/f"{b}-ceiling_rows.npy")
            scorer = T1Scorer(truth, reference, seed=0)
            floor, top = scorer.raw(reference), scorer.raw(ceiling)
            archived = read(OLD/"scores/t31-s17.json")["batches"][b]
            check(floor == archived["floor"] and top == archived["ceiling"], f"Different batch anchors: {b}")
            anchors = {k:(floor[k],top[k]) for k in T1_WEIGHTS}
            ceiling_z = model.encoder.encode(ceiling, genes).astype("float64")
            rows = []
            for j in jobs():
                for mode in MODES:
                    p = out/"predictions"/j["id"]/mode/"prediction.h5ad"
                    x = read_expression(p, genes, submitted=True)
                    raw = scorer.raw(x)
                    total = aggregate(raw, anchors)["score"]
                    rows.append(dict(batch=b, arm=f"{j['arm']}-{mode}", train=j["train"], seed=j["seed"],
                                     score=total, **raw))
                    del x
            put(path, dict(batch=b, prediction_seal_sha256=seal_sha, rows=rows, anchors=anchors,
                           encoded_ceiling_variance=float(ceiling_z.var(axis=0).sum())))
            print("scored", b, len(rows), flush=True)
        record = read(path)
        keys = {(r["batch"],r["train"],r["seed"],r["arm"]) for r in record["rows"]}
        check(record["prediction_seal_sha256"] == seal_sha and record["batch"] == b and len(record["rows"])==36
              and keys=={(b,t,s,a) for t in TRAINS for s in SEEDS for a in CANDIDATES}, "Invalid batch record")
        by_batch[b] = record
    rows = [r for b in BATCHES for r in by_batch[b]["rows"]] + old_rows()
    groups = group_means(rows)
    paired, diffs = exact_pairs(rows)
    diag = diagnostics(out,{b:by_batch[b]["encoded_ceiling_variance"] for b in BATCHES})
    q = [v for j in jobs() for v in read(out/"predictions"/j["id"]/"receipt.json")["expression"].values()]
    m = dict(groups=groups, paired=paired, diagnostics=diag, anchors={b:by_batch[b]["anchors"] for b in BATCHES},
             endpoint_diagnostics={arm:averages([read(out/"predictions"/j["id"]/"receipt.json")["latent"]
                                  for j in jobs() if j["arm"]==arm],
                                  ("total_variance","median_within_source_type_variance","mean_displacement","ESS"))
                                  for arm in ALPHAS},
             qc=dict(max_relative_error=max(v["max_relative_error"] for v in q),
                     min_density=min(v["nonzero_fraction"] for v in q),max_density=max(v["nonzero_fraction"] for v in q)),
             decision=decide(groups), rules=SCORE_RULES, prediction_seal_sha256=seal_sha,
             scoring_data_access=sorted(guard.opened))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=["batch","arm","train","seed",*FIELDS,"delta_vs_old_sampled_cp10k",
                                                "delta_vs_old_transfer_cp10k"], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for r in rows:
        d = diffs.get((r["arm"],*pair_key(r)), {})
        writer.writerow(dict(r,delta_vs_old_sampled_cp10k=d.get(OLD_MAIN),delta_vs_old_transfer_cp10k=d.get(OLD_TRANSFER)))
    put(out/"paired-scores.tsv", stream.getvalue())
    put(out/"metrics.json", m)
    put(out/"summary.md", summary_text(m))
    names = ["metrics.json","paired-scores.tsv","summary.md","scoring-opening.json",
             *(f"scored-batches/{b}.json" for b in BATCHES)]
    put(out/"score-seal.json", dict(prediction_seal_sha256=seal_sha, files={n:checksum(out/n) for n in names},
                                    recommended=m["decision"]["recommended"], attribution_arm=m["decision"]["attribution_arm"]))
    verify_score_seal(out)
    print("formal score sealed", m["decision"], flush=True)


FOCUS = ("Blood", "Endocardium", "Proepicardium", "NCC-derived", "SV-CM", "Ventricular_CM", "aSHF", "pSHF")
LATENT_KEYS = ("sw2", "variance_ratio", "center_cosine", "displacement_ratio", "type_tv", "matched_sw2",
               "composition_oracle_sw2", "truth_supported_fraction", "conditional_center_rms")
TYPE_KEYS = ("source_mass","truth_mass","predicted_mass","center_error","displacement_cosine",
             "displacement_length_ratio","variance_ratio","soft_assignment_ess")
DE_KEYS = ("up_hits", "down_hits", "pearson", "spearman")


def averages(rows, keys):
    result = {}
    for key in keys:
        v = [r[key] for r in rows if r[key] is not None]
        result[key] = float(np.mean(v)) if v else None
    return result


def centroid_movement(observed, forecast):
    a, b = np.linalg.norm(observed), np.linalg.norm(forecast)
    return (float(np.clip((observed @ forecast)/(a*b), -1, 1)) if a*b else None,
            float(b/a) if a else None)


def measure_sw(x, wx, y, wy, directions):
    args = [torch.as_tensor(a, dtype=torch.float64) for a in (x, wx/wx.sum(), y, wy/wy.sum())]
    return float(sliced_wasserstein2(*args, directions))


def latent_attribution(a, truth, truth_labels, source, source_labels, directions):
    z, w, q = a["z"], a["weight"], a["type_probs"]
    names = [str(n) for n in a["type_vocab"]]
    measure = w @ q
    truth_names = set(map(str, truth_labels))
    labels = sorted(set(names) | truth_names | set(map(str,source_labels)) | set(FOCUS))
    pt = np.array([np.mean(truth_labels == k) for k in names])
    w_truth = np.full(len(truth), 1./len(truth))
    truth_center, pred_center, start = truth.mean(axis=0), w @ z, source.mean(axis=0)
    cosine, ratio = centroid_movement(truth_center-start, pred_center-start)
    supported = (pt > 0) & (measure > 0)
    support_truth_mask = np.isin(truth_labels, np.array(names)[supported])
    factors = np.divide(pt, measure, out=np.zeros_like(pt), where=supported)
    composition_weights = w * (q @ factors)
    class_rows = {}
    weighted_errors = []
    for name in labels:
        target = truth[truth_labels == name]
        origin = source[source_labels == name]
        k = names.index(name) if name in names else None
        mass = float(measure[k]) if k is not None else 0.
        row = dict(source_n=len(origin), truth_n=len(target), source_mass=len(origin)/len(source),
                   truth_mass=len(target)/len(truth), predicted_mass=mass, center_error=None,
                   displacement_cosine=None, displacement_length_ratio=None, variance_ratio=None,
                   soft_assignment_ess=None)
        if mass > 0:
            class_w = w*q[:,k]/mass
            center = class_w @ z
            row["soft_assignment_ess"] = float(1/(class_w@class_w))
            if len(target):
                obs_center = target.mean(axis=0)
                row["center_error"] = float(np.linalg.norm(center-obs_center))
                weighted_errors.append((row["truth_mass"], row["center_error"]**2))
                if len(origin):
                    baseline = origin.mean(axis=0)
                    row["displacement_cosine"],row["displacement_length_ratio"] = centroid_movement(
                        obs_center-baseline, center-baseline)
                true_var = target.var(axis=0).sum()
                if true_var > 0:
                    row["variance_ratio"] = float(class_w @ np.square(z-center).sum(axis=1)/true_var)
        class_rows[name] = row
    matched_truth = truth[support_truth_mask]
    wm = np.ones(len(matched_truth))
    # Restrict both predictive and observed mixtures to identical coarse-type support for this comparison.
    matched_w = w * q[:,supported].sum(axis=1)
    global_row = dict(sw2=measure_sw(z,w,truth,w_truth,directions),
        variance_ratio=float(w @ np.square(z-pred_center).sum(axis=1)/truth.var(axis=0).sum()),
        center_cosine=cosine, displacement_ratio=ratio,
        type_tv=float(.5*sum(abs(r["predicted_mass"]-r["truth_mass"]) for r in class_rows.values())),
        matched_sw2=measure_sw(z,matched_w,matched_truth,wm,directions),
        composition_oracle_sw2=measure_sw(z,composition_weights,matched_truth,wm,directions),
        truth_supported_fraction=float(np.mean(support_truth_mask)),
        conditional_center_rms=float(np.sqrt(sum(p*v for p,v in weighted_errors)/sum(p for p,_ in weighted_errors))))
    return dict(global_metrics=global_row, types=class_rows)


def de_result(scorer, delta):
    from scipy.stats import spearmanr
    order = np.argsort(-np.asarray(delta, dtype=float))
    up = np.intersect1d(order[:len(scorer.up)], scorer.up)
    down = np.intersect1d(order[len(order)-len(scorer.down):], scorer.down)
    return dict(up_hits=len(up),down_hits=len(down),
                pearson=float(np.corrcoef(delta,scorer.true_delta)[0,1]),
                spearman=float(spearmanr(delta,scorer.true_delta).statistic)), (up,down)


def skill_contributions(batch, rows, anchors, chosen):
    arms = (OLD_MAIN, chosen, RECON)
    skills = {}
    for arm in arms:
        by_seed = {}
        for r in rows:
            if r["batch"] != batch or r["arm"] != arm:
                continue
            result = aggregate(r, anchors)
            check(abs(result["score"]-float(r["score"]))<1e-8, "Skill decomposition does not reproduce score")
            by_seed[(r["train"],r["seed"])] = result["skill"]
        skills[arm] = averages(by_seed.values(), T1_WEIGHTS)
    result = {}
    for k, weight in T1_WEIGHTS.items():
        old, new, upper = [skills[a][k] for a in arms]
        result[k] = dict(weight=weight, old_skill=old, new_skill=new, reconstruct_skill=upper,
                         delta_skill=new-old, gap_skill=upper-new, delta_points=100*weight*(new-old),
                         gap_points=100*weight*(upper-new))
    return result


def score_rows(out):
    rows = []
    with (out/"paired-scores.tsv").open() as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            rows.append(dict(batch=r["batch"],arm=r["arm"],train=int(r["train"]) if r["train"] else None,
                             seed=int(r["seed"]) if r["seed"] else None, **{k:float(r[k]) for k in FIELDS}))
    return rows


def posthoc_batch(batch, chosen, cohort, encoder, directions, rows, anchors, forecasts):
    from collections import Counter
    genes = list(encoder.output_genes)
    reference = cohort.expression
    truth_rows = VALIDATION/f"{batch}-truth_rows.npy"
    expression = read_expression(TARGET,genes,truth_rows)
    truth = encoder.encode(expression, genes).astype("float64")
    ceiling = encoder.encode(read_expression(TARGET,genes,VALIDATION/f"{batch}-ceiling_rows.npy"), genes).astype("float64")
    obj = ad.read_h5ad(TARGET, backed="r")
    try:
        labels = np.array([coarse_label(s) for s in obj.obs["celltype"].iloc[np.load(truth_rows)]])
    finally:
        obj.file.close()
    scorer = T1Scorer(expression,reference,seed=0)
    source = cohort.snapshot.z.numpy()
    source_labels = np.array(cohort.snapshot.type_vocab)[cohort.snapshot.cell_type.numpy()]
    # The reference cache and fixed scoring row file must induce exactly the same ordering and means.
    data = {}
    counts = {key:Counter() for key in ("gained_up","lost_up","gained_down","lost_down")}
    for train in TRAINS:
        for seed in SEEDS:
            label = f"t{train}-s{seed}"
            entry, hits = {}, {}
            for key in ("old","new"):
                endpoint, means = forecasts[label][key]
                stat, indices = de_result(scorer, means-scorer.reference_mean)
                hits[key] = indices
                entry[key] = dict(de=stat, latent=latent_attribution(endpoint,truth,labels,source,source_labels,directions))
            changes = {}
            for k, direction in enumerate(("up","down")):
                new, old = map(set,(hits["new"][k],hits["old"][k]))
                for sign, indices in (("gained",new-old),("lost",old-new)):
                    mode = f"{sign}_{direction}"
                    names = sorted(genes[i] for i in indices)
                    counts[mode].update(names)
                    changes[mode] = names
            entry["hit_changes"] = changes
            data[label] = entry
    groups, all_names = {}, sorted({k for r in data.values() for k in r["new"]["latent"]["types"]})
    for key in ("old","new"):
        vals = [r[key] for r in data.values()]
        types = {k:averages([r["latent"]["types"][k] for r in vals], TYPE_KEYS) for k in all_names}
        groups[key] = dict(global_metrics=averages([r["latent"]["global_metrics"] for r in vals], LATENT_KEYS),
                           types=types, de=averages([r["de"] for r in vals], DE_KEYS))
    changes = {k:dict(sorted(v.items(), key=lambda pair:(-pair[1],pair[0]))) for k,v in counts.items()}
    gains = {k:float(np.mean([len(r["hit_changes"][k]) for r in data.values()])) for k in counts}
    return dict(skill=skill_contributions(batch,rows,anchors,chosen), groups=groups,
                true_de=dict(up=len(scorer.up), down=len(scorer.down)), hit_change_counts=changes,
                mean_hit_changes=gains, per_seed=data, truth_rows=len(truth), truth_variance=float(truth.var(axis=0).sum()),
                source_to_truth_sw2=measure_sw(source,np.ones(len(source)),truth,np.ones(len(truth)),directions),
                ceiling_to_truth_sw2=measure_sw(ceiling,np.ones(len(ceiling)),truth,np.ones(len(truth)),directions))


def interpret(batches):
    remaining = [r["groups"]["new"]["global_metrics"]["composition_oracle_sw2"] > r["ceiling_to_truth_sw2"]
                 for r in batches.values()]
    rms, tv, coverage = [np.mean([r["groups"]["new"]["global_metrics"][k] for r in batches.values()])
                         for k in ("conditional_center_rms","type_tv","truth_supported_fraction")]
    gaps = {k:float(np.mean([r["skill"][k]["gap_points"] for r in batches.values()])) for k in T1_WEIGHTS}
    largest = max(gaps, key=gaps.get)
    labels = sorted(set.union(*(set(r["groups"]["new"]["types"]) for r in batches.values())))
    composition, centers = {}, {}
    for label in labels:
        rows = [r["groups"]["new"]["types"][label] for r in batches.values() if label in r["groups"]["new"]["types"]]
        composition[label] = float(np.mean([r["predicted_mass"]-r["truth_mass"] for r in rows]))
        centers[label] = float(np.mean([r["truth_mass"]*(r["center_error"] or 0.)**2 for r in rows]))
    imbalance = sorted(composition,key=lambda k:abs(composition[k]),reverse=True)[:3]
    center_types = sorted(centers,key=centers.get,reverse=True)[:3]
    metric = dict(de_score="DES",de_direction="DCS",mmd_u="MMD²",variogram="CSS")[largest]
    diagnosis = (f"新模型类型占比的平均总变差为 {tv:.3f}。占比误差最大的类型为 "
                 + "、".join(f"{k}（预测减实测 {100*composition[k]:+.1f} 个百分点）" for k in imbalance)
                 + f"。共同类型覆盖 {100*coverage:.2f}% 的实测细胞。按实测占比加权的类中心 RMS 误差为 {rms:.2f}，"
                 + "、".join(center_types) + " 对中心误差的贡献最大。")
    if all(remaining):
        direction = "纯潜空间 G2（type_linear）"
        rationale = (f"建议下一轮先检验{direction}。三批在替换为实测类型占比后，预测与实测的 SW₂ 仍均高于同批两组实测细胞间的距离。"
                     f"现有解码头用实测潜坐标重建已能超过 60 分，最大的单项预测缺口在 {metric}（{gaps[largest]:.2f} 分）。"
                     "可固定运动场、解码器及输出口径，只比较 G1 与在增长率中增加共享线性状态项的 G2，"
                     "在早期留出细胞上检验类中心和总体分布是否同时靠近观测。G2 只能重加权已有粒子，"
                     "若预测没有覆盖目标位置，仍须单独检验漂移。")
    else:
        direction = "冻结 30 维潜空间的轻量非线性解码头"
        rationale = (f"建议下一轮先检验{direction}。在 {len(remaining)-sum(remaining)}/3 批上，"
                     "匹配实测类型占比后的潜空间距离已落入同批实测切片之间的距离范围。"
                     f"四项中仍有 {metric} 的 {gaps[largest]:.2f} 分预测缺口。"
                     "可固定相同的粒子、权重与随机流，先用早期留出细胞的实测潜坐标比较两种解码头，再检查预测表达。")
    return dict(direction=direction, diagnosis=diagnosis, rationale=rationale,
                largest_skill_gap_points=gaps, residual_above_empirical_split_count=sum(remaining),
                limitations="单次对比同时改变了训练配置、动力学和校准。软类型占比受读出器影响。两种后续方案均未在本轮拟合，其增益仍待独立实验。")


def posthoc_text(s):
    chosen = s["attribution_arm"]
    batches = s["batches"]
    def fmt(x, digits=3):
        return "—" if x is None else f"{x:.{digits}f}"
    def mean_global(group,key):
        return float(np.mean([r["groups"][group]["global_metrics"][key] for r in batches.values()]))
    new_sw, old_sw = [mean_global(k,"sw2") for k in ("new","old")]
    between = float(np.mean([r["ceiling_to_truth_sw2"] for r in batches.values()]))
    new_oracle = mean_global("new","composition_oracle_sw2")
    unadjusted = mean_global("new","matched_sw2")
    total_gap = sum(np.mean([v["skill"][k]["gap_points"] for v in batches.values()]) for k in T1_WEIGHTS)
    lines = ["# E10.5 事后误差归因", "", "**事后只读归因，不用于修改本轮评分或选型。**", "",
             f"正式评分已冻结。较优主候选为 {DISPLAY[chosen]}。三批上，新终点对真值的平均 SW₂ 为 {new_sw:.3f}，"
             f"旧版为 {old_sw:.3f}，同批两组实测细胞之间为 {between:.3f}。用真实类型占比重新混合预测分布后，"
             f"共同类型上的 SW₂ 从 {unadjusted:.3f} 变为 {new_oracle:.3f}。"
             f"相对同一解码头的实测编码重建，主候选仍有 {total_gap:.2f} 分缺口。", "",
             s["interpretation"]["rationale"], "", s["interpretation"]["diagnosis"], "",
             s["interpretation"]["limitations"], "",
             "## 四项技能分的来源", "",
             "每格依次给出相对旧版的得分变化、距同批原地重建的剩余分数。表内已乘正式权重并换算为百分制分数，"
             "各列可相加。JSON 保留乘权前的技能分。", "",
             "|批次|DES|DCS|MMD²|CSS|合计|","|---|---:|---:|---:|---:|---:|"]
    for b,r in batches.items():
        pairs = [(r["skill"][k]["delta_points"],r["skill"][k]["gap_points"]) for k in T1_WEIGHTS]
        pairs += [(sum(x for x,_ in pairs),sum(y for _,y in pairs))]
        lines.append("|"+b+"|"+"|".join(f"{x:+.2f} / {y:+.2f}" for x,y in pairs)+"|")
    lines += ["", "## 潜空间与类型组成", "",
             "|批次|动力学|SW₂ ↓|预测/实测方差|质心方向余弦|位移长度比|类型占比 TV|匹配类型 SW₂|实测占比重混 SW₂|类中心 RMS|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b,r in batches.items():
        for key in ("old","new"):
            g = r["groups"][key]["global_metrics"]
            lines.append("|"+"|".join([b,"v1.0.0" if key=="old" else "v1.0.2a",*(fmt(g[k]) for k in
                ("sw2","variance_ratio","center_cosine","displacement_ratio","type_tv","matched_sw2","composition_oracle_sw2","conditional_center_rms"))])+"|")
    lines += ["", "SW₂ 在冻结的原始 30 维坐标上，用同一组 128 个单位方向及增长权重计算。质心位移从实测 E9.5 起算。"
              "重混只调整软类型的混合占比，各类型内的坐标和条件分布保持固定。类中心 RMS 按实测类型占比加权。"
              "预测端使用软分类，实测端使用注释，分类误差也会影响两者的差。", "",
              "下表每格的顺序为旧版 / 新版。占比按百分数列出，中心误差为 30 维欧氏距离，方差比为类内预测总方差除以实测总方差。", "",
              "|批次|粗类型|实测占比 %|预测占比 %|中心误差|位移方向余弦|类内方差比|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for b,r in batches.items():
        for label in FOCUS:
            old,new = [r["groups"][k]["types"][label] for k in ("old","new")]
            vals = [b,label,fmt(100*new["truth_mass"],2)]
            for k in ("predicted_mass","center_error","displacement_cosine","variance_ratio"):
                mult = 100 if k == "predicted_mass" else 1
                vals.append(" / ".join(fmt(v[k]*mult if v[k] is not None else None,2) for v in (old,new)))
            lines.append("|"+"|".join(vals)+"|")
    lines += ["", "横线表示相应类型缺少观测或位移无法定义。全类型、有效支持量和每个种子的结果保存在 JSON。", "",
              "## 差异基因", "",
              "|批次|实测上 / 下调|上调命中 旧 / 新|下调命中 旧 / 新|Pearson 旧 / 新|Spearman 旧 / 新|新增 / 丢失上调命中|新增 / 丢失下调命中|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for b,r in batches.items():
        up, down = r["true_de"]["up"], r["true_de"]["down"]
        vals = [b,f"{up} / {down}"]
        for k in DE_KEYS:
            vals.append(" / ".join(fmt(r["groups"][a]["de"][k],1 if k.endswith("hits") else 3) for a in ("old","new")))
        for d in ("up","down"):
            vals.append(" / ".join(fmt(r["mean_hit_changes"][k+"_"+d],1) for k in ("gained","lost")))
        lines.append("|"+"|".join(vals)+"|")
    lines += ["", "以 E9.5 为参照，对全部 32,285 个基因做 Mann–Whitney 检验，BH 阈值 0.05，"
              "均值变化绝对值至少 0.25。按正式 DES 的排序取同数目预测上调及下调基因，与实测集合求交。"
              "命中数为 9 个配对种子的均值。相关系数覆盖全基因，JSON 列出每个种子增加或丢失的具体基因。",
              "", "正式评分见 [验收报告](summary.md)。归因明细与评分封存见 [归因数据](posthoc-attribution.json) 和 [评分指纹](score-seal.json)。"]
    return "\n".join(lines)+"\n"


def posthoc(out, guard):
    verify_prediction_seal(out)
    score_record = verify_score_seal(out)
    score_sha = checksum(out/"score-seal.json")
    guard.target_open = True
    verify(TARGET,_manifest()["validation"]["target_sha256"])
    m = read(out/"metrics.json")
    chosen = score_record["attribution_arm"]
    check(chosen == m["decision"]["attribution_arm"] and chosen.endswith("-sampled"), "Wrong registered attribution arm")
    arm = chosen.rsplit("-",1)[0]
    model = load_model()
    cohort = load_reference(model)
    genes = list(model.encoder.output_genes)
    reference = read_expression(DEFAULT_SOURCE,genes,VALIDATION/"reference_rows.npy")
    check((cohort.expression != reference).nnz == 0, "Different expression reference for attribution")
    generator = torch.Generator(device="cpu").manual_seed(0)
    dirs = torch.nn.functional.normalize(torch.randn(128,30,dtype=torch.float64,generator=generator),dim=1)
    forecasts = {}
    for train in TRAINS:
        for seed in SEEDS:
            label = f"t{train}-s{seed}"
            entry = {}
            for key, ep, expr in (
                    ("old", OLD/label/"endpoints.npz", ABLATION/f"sampled-{label}"/"prediction.h5ad"),
                    ("new", out/"predictions"/f"{arm}-{label}"/"endpoints.npz",
                     out/"predictions"/f"{arm}-{label}"/"sampled/prediction.h5ad")):
                with np.load(ep) as a:
                    np.testing.assert_array_equal(a["barcodes"],cohort.barcodes)
                    endpoint = {k:a[k] for k in ("z","weight","type_probs","type_vocab")}
                x = read_expression(expr,genes,submitted=True)
                means = (x.toarray() if sparse.issparse(x) else x).mean(axis=0)
                entry[key] = (endpoint, means)
            forecasts[label] = entry
    rows = score_rows(out)
    batches = {}
    for b in BATCHES:
        batches[b] = posthoc_batch(b,chosen,cohort,model.encoder,dirs,rows,m["anchors"][b],forecasts)
        print("posthoc",b,flush=True)
    s = dict(scope="事后只读归因，不用于修改本轮评分或选型", attribution_arm=chosen, comparator=OLD_MAIN,
        score_seal_sha256=score_sha, directions_seed=0, directions_sha256=array_sha(dirs.numpy()), directions_count=128,
        metric_space="frozen raw 30-D PCA, weighted forecast against equal-weight truth", batches=batches,
        interpretation=interpret(batches))
    put(out/"posthoc-attribution.json", s)
    put(out/"posthoc-attribution.md",posthoc_text(s))
    verify_score_seal(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = dict(preflight=preflight, health=health, generate=generate, seal=seal, score=score, posthoc=posthoc)
    parser.add_argument("stage", choices=list(steps))
    parser.add_argument("--run", type=Path, default=OUT)
    options = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        DataGuard().run(lambda guard: steps[options.stage](options.run.resolve(),guard))


if __name__ == "__main__":
    main()

