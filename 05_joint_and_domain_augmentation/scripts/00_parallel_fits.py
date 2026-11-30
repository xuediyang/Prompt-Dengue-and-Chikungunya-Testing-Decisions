"""Run the original implicit transfer fits concurrently, preserving fold isolation."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from new_methods import ROOT, STUDY, PREVIOUS, fit_implicit

FOLDERS = {"joint": "02_加权联合训练", "feda": "03_域特征增强"}
GRID = {"joint": (0., .1, .5), "feda": (1e-5, 1e-4, 1e-3)}


def main():
    path = STUDY / "03_futian_baselines/00_shared_cohort_and_folds/共同评价数据.parquet"
    fd = pd.read_parquet(path, columns=["双热阳性", "outer", *(f"inner_{i}" for i in range(5))])
    ix = np.load(PREVIOUS / "intermediate/candidate_indices.npy")
    n = len(fd)
    candidate = fd.iloc[ix]
    y = candidate["双热阳性"].to_numpy(int)
    outer = candidate.outer.to_numpy()
    xs = sparse.load_npz(ROOT / "intermediate/hospital_source_features.npz")
    xt = sparse.load_npz(PREVIOUS / "intermediate/hospital_features.npz")
    ys = np.load(ROOT / "intermediate/hospital_source_labels.npy")
    jobs = []
    progress = {}
    for kind, folder in FOLDERS.items():
        location = ROOT / folder
        (location / "models").mkdir(parents=True, exist_ok=True)
        file = location / "拟合进度.csv"
        progress[kind] = pd.read_csv(file).to_dict("records") if file.exists() else []
        for param in GRID[kind]:
            for fold in range(5):
                jobs.append((kind, location, fold, param, file))

    def fit(job):
        kind, location, fold, param, _ = job
        prefix = f"fold{fold}_param{param}"
        cal_file = location / f"{prefix}_development.npy"
        test_file = location / f"{prefix}_test.npy"
        model_file = location / "models" / f"{prefix}.joblib"
        if all(p.exists() for p in (cal_file, test_file, model_file)):
            previous = pd.DataFrame(progress[kind])
            if len(previous):
                old = previous.loc[previous["外层折"].eq(fold) & previous["参数"].eq(param)
                                   & previous["内层"].astype(str).isin(["0", "1", "2"])]
                if len(old) == 3 and old["converged"].eq(True).all():
                    assert np.load(cal_file, mmap_mode="r").shape == np.load(test_file, mmap_mode="r").shape == (n,)
                    assert joblib.load(model_file)["converged"]
                    return None
        develop = outer != fold
        inner = candidate[f"inner_{fold}"].to_numpy()
        cal = np.zeros(n, np.float32)
        logs = []
        for j in range(4):
            if j < 3:
                tr, eval_mask = develop & (inner != j), develop & (inner == j)
            else:
                tr, eval_mask = develop, ~develop
            assert not np.any(tr & eval_mask)
            bundle = fit_implicit(xs, xt, ys, y, tr, kind, param)
            score = expit(xt[eval_mask] @ bundle["target_coef"] + bundle["target_intercept"])
            if j < 3:
                cal[ix[eval_mask]] = score
            else:
                ext = np.zeros(n, np.float32)
                ext[ix[eval_mask]] = score
                bundle.update(research_only=True, kind=kind, parameter=param, outer_fold=fold,
                              encoder_reference="01_hospital_training/models/transfer_source_lr.joblib")
            log = {k: v for k, v in bundle.items() if k not in ["parameters", "target_coef"]}
            log.update({"外层折": fold, "内层": j if j < 3 else "外层重拟合", "参数": param, "方法": kind})
            logs.append(log)
        np.save(cal_file, cal)
        np.save(test_file, ext)
        joblib.dump(bundle, model_file)
        return logs

    # Large feature matrices are shared by threads. No worker changes the
    # model, grid, objective or training rows used by the sequential version.
    ordered = sorted(jobs, key=lambda j: (j[2], j[0] != "joint", GRID[j[0]].index(j[3])))
    with ThreadPoolExecutor(max_workers=int(os.environ.get("TRANSFER_WORKERS", "5"))) as executor:
        futures = {executor.submit(fit, job): job for job in ordered}
        for f in as_completed(futures):
            kind, _, fold, param, file = futures[f]
            current = f.result()
            if current is not None:
                progress[kind] = [r for r in progress[kind] if not (r["外层折"] == fold and r["参数"] == param)]
                progress[kind].extend(current)
                stage = file.with_suffix(".tmp")
                pd.DataFrame(progress[kind]).to_csv(stage, index=False, encoding="utf-8-sig")
                stage.replace(file)
            print(kind, "fold", fold, "parameter", param, "reused" if current is None else "completed", flush=True)


if __name__ == "__main__":
    main()
