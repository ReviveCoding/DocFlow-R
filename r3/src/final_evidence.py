"""Verify the real fitted models, field supervision and held-out comparisons before rendering a final report."""

from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter
import argparse, json, os
import numpy as np
from data import AD, REG, BASE, RES, STORE, read, write, sha_file, digest
from statistics_report import ci

SEEDS = (17, 41, 73)
ARMS = (
    "random",
    "raw_confidence",
    "calibrated_error_risk",
    "uncertainty_boundary",
    "predicted_net_benefit",
)
CPU_REFERENCE_SHA256 = "00819a78ff232e7b15edeb14d5fe714d7ec7edcac12d7649d7ff925119443419"
NAMES = {
    "keep_original": "원본 유지",
    "random": "무작위",
    "raw_confidence": "원시 신뢰도",
    "calibrated_error_risk": "보정한 오류 위험",
    "uncertainty_boundary": "불확실성 경계",
    "predicted_net_benefit": "예측 순편익",
    "continuation": "추가 라벨 없는 연속 학습",
}


def expected():
    arms = {
        AD: ["v0", *ARMS, "continuation"],
        REG: ["v0", "raw_confidence", "predicted_net_benefit"],
    }
    return [(c, s, a) for c in (AD, REG) for s in SEEDS for a in arms[c]] + [
        (c, 17, "oof" + str(j)) for c in (AD, REG) for j in range(3)
    ]


def present():
    req = [
        RES / "finish_freeze.json",
        RES / "resource_receipt.json",
        RES / "neural_profile_results.json",
        RES / "same_ids_label_quality.json",
        RES / "fits" / (AD + "-17-pilot-cpu.json"),
        RES / "fits" / (AD + "-17-pilot-cuda.json"),
        BASE / "cpu_reference_evidence.tar.gz",
    ]
    req += [RES / "final" / (c + ".json") for c in (AD, REG)]
    req += [RES / "fits" / f"{c}-{s}-{a}.json" for c, s, a in expected()]
    req += [RES / "matching" / f"{c}-{s}-all.json" for c in (AD, REG) for s in SEEDS]
    return [str(p.relative_to(BASE)) for p in req if not p.is_file()]


def verify():
    missing = present()
    if missing:
        raise RuntimeError(f"Still pending: {len(missing)} required artifacts; first: {missing[0]}")
    receipt = read(RES / "resource_receipt.json")
    assert sha_file(BASE / "cpu_reference_evidence.tar.gz") == CPU_REFERENCE_SHA256
    freeze = read(RES / "finish_freeze.json")
    reg = read(STORE / "registry.json")
    assert (
        list(SEEDS) == freeze["seeds"]
        and len(expected()) == 36
        and freeze["data_identity"] == sha_file(STORE / "registry.json")
    )
    for name, checksum in freeze["bound"].items():
        assert sha_file(RES / name) == checksum, name
    for name, checksum in freeze["code_sha256"].items():
        assert sha_file(BASE / "src" / name) == checksum, name
    pilots = {
        device: read(RES / "fits" / f"{AD}-17-pilot-{device}.json") for device in ("cpu", "cuda")
    }
    for device, pilot in pilots.items():
        assert (
            pilot["device"] == device and pilot["optimizer_updates"] == 16 and pilot["seconds"] > 0
        )
        assert pilot["nonpadding_tokens"] > 0 and 1 <= len(pilot["train_documents"]) <= 8
    measured = Counter()
    queries = Counter()
    matched = {}
    per_fit = {}
    cost = {}
    auxiliary = {}
    for c, s, a in expected():
        key = f"{c}-{s}-{a}"
        fit = read(RES / "fits" / (key + ".json"))
        assert fit["optimizer_updates"] > 0 and fit["nonpadding_tokens"] > 0
        assert fit["checkpoint_sha256"] == sha_file(BASE / "checkpoints" / (key + ".pt")), key
        measured["training_seconds"] += fit["seconds"]
        measured["updates"] += fit["optimizer_updates"]
        measured["tokens"] += fit["nonpadding_tokens"]
        per_fit[key] = {
            "optimizer_updates": fit["optimizer_updates"],
            "nonpadding_tokens": fit["nonpadding_tokens"],
            "seconds": fit["seconds"],
            "peak_cuda_mib": fit["peak_cuda_mib"],
            "checkpoint_sha256": fit["checkpoint_sha256"],
        }
        if a in ARMS:
            q = read(RES / "queries" / (key + ".json"))
            paid = {(i, t) for i, answers in q["labels"].items() for t in answers}
            active = {(i, t) for i, labels in fit["active_labels"].items() for t in labels}
            assert paid == active and all(len(fields) <= 4 for fields in q["labels"].values()), key
            assert len(paid) == q["K_obtained"] and len(q["ledger"]) <= (125 if c == AD else 120)
            queries["successful"] += len(paid)
            queries["attempts"] += len(q["ledger"])
        if a in ARMS or a == "continuation":
            match = read(RES / "matching" / f"{c}-{s}-all.json")
            assert [
                fit["forward_sha256"],
                fit["optimizer_updates"],
                fit["nonpadding_tokens"],
            ] == match["same_forward_schedule"], key
            if a == "continuation":
                assert not fit["active_labels"], key
            else:
                assert len(paid) == match["K"][a], key
    for c in (AD, REG):
        data = read(RES / "final" / (c + ".json"))
        selected = freeze["settings"][c]
        ids = sorted(
            (
                i
                for i, v in reg.items()
                if v["corpus"] == c and v["role"] == "final" and "utl" in v["cohorts"]
            ),
            key=lambda i: digest("study-order" + i),
        )
        pairs = [
            ("v0", "predicted_net_benefit", "v0", selected["immediate"]),
            (
                "predicted_net_benefit",
                "keep_original",
                selected["selector"],
                "keep_original",
            ),
            ("predicted_net_benefit", "keep_original", "v0", "keep_original"),
        ]
        if c == AD:
            pairs.append(
                (
                    "predicted_net_benefit",
                    "keep_original",
                    "continuation",
                    "keep_original",
                )
            )
        diffs = []
        for s in SEEDS:
            cached = {}

            def values(arm, policy):
                key = (arm, policy)
                if key not in cached:
                    val = read(RES / "evaluations" / "final" / f"{c}-{s}-{arm}-{policy}-11.json")
                    assert all(i in val["documents"] for i in ids)
                    cached[key] = np.asarray([val["documents"][i]["score"]["loss"] for i in ids])
                    events = [event for i in ids for event in val["documents"][i]["actions"]]
                    assert all(
                        all(
                            sum(event["action"] == a for event in val["documents"][i]["actions"])
                            <= 1
                            for a in ("crop", "review")
                        )
                        for i in ids
                    )
                    cost[f"{c}/{s}/{arm}/{policy}"] = {
                        "documents": len(ids),
                        "crop_attempts": sum(e["action"] == "crop" for e in events),
                        "crop_logical_calls": sum(
                            e.get("logical", 0) for e in events if e["action"] == "crop"
                        ),
                        "crop_physical_calls": sum(
                            e.get("physical", 0) for e in events if e["action"] == "crop"
                        ),
                        "review_attempts": sum(e["action"] == "review" for e in events),
                        "unresolved_reviews": sum(e["state"] == "unresolved" for e in events),
                        "unsuccessful_crops": sum(
                            e["action"] == "crop" and e["state"] != "ok" for e in events
                        ),
                        "failed_documents": sum(
                            bool(val["documents"][i].get("pipeline_failed")) for i in ids
                        ),
                    }
                    rows = [val["documents"][i] for i in ids]
                    by_key = {}
                    for row in rows:
                        for field, counters in row["score"]["per_key"].items():
                            total = by_key.setdefault(field, Counter())
                            total.update(counters)
                            total["documents"] += 1
                    auxiliary[f"{c}/{s}/{arm}/{policy}"] = {
                        "documents": len(rows),
                        "uniform_document_loss": float(
                            np.mean([r["score"]["uniform_loss"] for r in rows])
                        ),
                        "exact": sum(r["score"]["exact"] for r in rows),
                        "gold_cells": sum(r["score"]["gold_cells"] for r in rows),
                        "perfect_rows": sum(r["score"]["perfect_rows"] for r in rows),
                        "row_den": sum(r["score"]["row_den"] for r in rows),
                        "evidence_iou_sum": sum(r["evidence_iou_sum"] for r in rows),
                        "evidence_iou_count": sum(r["evidence_iou_count"] for r in rows),
                        "fixed": sum(r["transitions"].get("fixed", 0) for r in rows),
                        "harmed": sum(r["transitions"].get("harmed", 0) for r in rows),
                        "per_field": by_key,
                        "calibration": val["calibration_by_cohort"].get("utl"),
                    }
                return cached[key]

            diffs.append(np.stack([values(a, b) - values(d, e) for a, b, d, e in pairs], axis=1))
        fresh = ci(ids, np.mean(diffs, axis=0), reg)
        saved = data["utl"]["paired"]
        for k in ["mean", "ordinary_95", "adjusted_98_75"]:
            np.testing.assert_allclose(fresh[k], saved[k], rtol=0, atol=5e-13)
        matched[c] = {
            "document_count": len(ids),
            "paired": saved,
            "budget_support": freeze["support"][c],
            "dev_chosen": selected,
            "official": data["utl"]["official_f1_by_seed_arm"],
            "secondary_cohorts": {k: v["paired"] for k, v in data.items() if k != "utl"},
        }
    service = read(RES / "service_fault_tests_anchor.json")
    assert all(service["results"].values())
    return {
        "verified_core_fits": len(per_fit),
        "per_fit": per_fit,
        "resource_receipt": receipt,
        "pilots": pilots,
        "roster_audit": read(RES / "preoutcome_controls.json")["roster"],
        "historical_replay": read(RES / "historical_replay.json"),
        "representation": read(RES / "representation_audit.json")["counts"],
        "training_counts": dict(measured),
        "label_counts": dict(queries),
        "all_bought_labels_active": True,
        "comparisons": matched,
        "heldout_action_cost": cost,
        "field_row_and_evidence": auxiliary,
        "neural_service": read(RES / "neural_profile_results.json"),
        "same_ids_quality": read(RES / "same_ids_label_quality.json"),
        "all_deltas_and_intervals_recomputed": True,
        "data_sha256": freeze["data_identity"],
        "reader": read(RES / "reader_provenance.json"),
    }


def report(v):
    ad = v["comparisons"][AD]
    reg = v["comparisons"][REG]
    choices = ad["dev_chosen"]
    p = ad["paired"]
    lab = [
        "C1 즉시 라우팅",
        "C2 같은 라벨 수에서 선택기",
        "C3 업데이트 효과",
        "C4 추가 라벨 효과",
    ]
    controls = [
        NAMES[choices["immediate"]],
        NAMES[choices["selector"]],
        "시드가 같은 v0",
        "추가 라벨 없는 연속 학습",
    ]
    lines = [
        "# DocFlow-R 최종 실험 결과",
        "",
        "Ad-buy 주평가의 동일 문서·시드에서 계산한 가중 손실 차이다. 음수이면 제안 방법의 손실이 더 작다. 3개 시드와 20,000회 원본 집단 재표집을 사용했다.",
        "",
        "| 비교 | 대조군 | 손실 차이 | 가족 오류율 보정 98.75% 구간 | 판정 |",
        "|---|---|---:|---|---|",
    ]
    for j, name in enumerate(lab):
        lower, upper = p["adjusted_98_75"][j]
        ok = p["registered_claims_eligible"][j]
        status = (
            "동일 예산 조건 미충족"
            if not ok
            else "최소 실용 효과 충족"
            if p["practical"][j]
            else "통계적 우월성"
            if p["superior"][j]
            else "제안 방법 손실 증가"
            if lower > 0
            else "우월성 판정 보류"
        )
        lines.append(
            f"| {name} | {controls[j]} | {p['mean'][j]:+.5f} | [{lower:+.5f}, {upper:+.5f}] | {status} |"
        )
    lines += [
        "",
        f"주평가 문서는 {ad['document_count']}건, 원본 집단은 {p['clusters']}개다. 계약번호·총액·행별 금액에 가중치 3을 적용했다. 조정 구간 상한이 −0.01 미만이면 최소 실용 효과를 충족한다.",
        "",
        "## Registration 보조 평가",
        "",
        f"미관측 양식 후보 {reg['document_count']}건을 평가했다. 공식 문서 ID가 겹치는 과거 사용 문서를 제외했다. 이 보조 말뭉치의 평가 양식은 과거 프로젝트에 등장했다. 등록번호의 가중치는 3이다.",
        "",
        "| 비교 | 손실 차이 | 문서 집단 95% 구간 |",
        "|---|---:|---|",
    ]
    for j, name in enumerate(lab[:3]):
        lower, upper = reg["paired"]["ordinary_95"][j]
        lines.append(f"| {name} | {reg['paired']['mean'][j]:+.5f} | [{lower:+.5f}, {upper:+.5f}] |")
    lines += [
        "",
        "## 추출 성능과 자원",
        "",
        "| 말뭉치 | 모델·정책 | 공식 micro F1 | 공식 macro F1 |",
        "|---|---|---:|---:|",
    ]
    for c, item in [(AD, ad), (REG, reg)]:
        for a, m in [
            ("v0", "keep_original"),
            ("v0", "predicted_net_benefit"),
            ("predicted_net_benefit", "keep_original"),
        ]:
            rows = [item["official"][f"{s}/{a}/{m}"] for s in SEEDS]
            lines.append(
                f"| {c} | {a} / {NAMES[m]} | {np.mean([x['micro_f1'] for x in rows]):.4f} | {np.mean([x['macro_f1'] for x in rows]):.4f} |"
            )
    tc = v["training_counts"]
    lines.extend(
        [
            "",
            "같은 문서를 세 시드에서 평가했다. 필드·행 분수는 시드별 건수를 합산한 값이며, 균일 가중 손실은 문서·시드 평균이다.",
            "",
            "| 말뭉치 | 추출·행동 | 엄격 일치 필드/참값 | 완전 일치 행/행 분모 | 평균 근거 IoU | 균일 가중 손실 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for c in (AD, REG):
        for arm, method in [
            ("v0", "keep_original"),
            ("v0", "predicted_net_benefit"),
            ("predicted_net_benefit", "keep_original"),
        ]:
            rows = [v["field_row_and_evidence"][f"{c}/{s}/{arm}/{method}"] for s in SEEDS]

            def total(name):
                return sum(x[name] for x in rows)

            row_score = (
                f"{total('perfect_rows'):,}/{total('row_den'):,}"
                if total("row_den")
                else "해당 없음"
            )
            iou = (
                f"{total('evidence_iou_sum') / total('evidence_iou_count'):.4f}"
                if total("evidence_iou_count")
                else "해당 없음"
            )
            lines.append(
                f"| {c} | {arm} / {NAMES[method]} | {total('exact'):,}/{total('gold_cells'):,} | {row_score} | {iou} | {total('uniform_document_loss') / len(rows):.4f} |"
            )
    q = v["label_counts"]
    prof = v["neural_service"]
    lat = prof["metrics"]["p95"]
    warm50 = prof["metrics"]["p50"]
    cold = prof["metrics"]["cold"]
    ql = v["same_ids_quality"]
    lines += [
        "",
        f"체크포인트 {v['verified_core_fits']}개의 해시를 원장과 대조했다. 본 실험의 옵티마이저 업데이트는 {tc['updates']:,}회, 중복 창을 포함한 텍스트 토큰은 {tc['tokens']:,}개, 기록된 훈련 시간 합계는 {tc['training_seconds'] / 3600:.2f}시간이다. 각 획득군·시드를 합산해 선택 필드 {q['attempts']:,}회 질의에서 {q['successful']:,}개 유효 감독을 얻었다. 성공 필드와 실제 손실 계산에 사용한 필드 ID가 일치했다. 주석 검토 시간은 미측정이다. 지급한 외부 API 비용은 0이다.",
        "",
        f"같은 필드 {ql['K']}개에 의사라벨 또는 기존 정답을 적용한 시드 17의 개발 손실은 각각 {ql['dev_pseudo_loss']:.5f}, {ql['dev_existing_gold_loss']:.5f}였다.",
        "",
        "## 서비스 재현",
        "",
        f"개발 문서 {prof['dev_documents']}건, 독립 프로세스 {prof['paired_blocks']}쌍으로 시험했다. 첫 요청 지연의 평균은 {cold['baseline']:.4f}초에서 {cold['optimized']:.4f}초, 준비 후 p50은 {warm50['baseline']:.4f}초에서 {warm50['optimized']:.4f}초, p95는 {lat['baseline']:.4f}초에서 {lat['optimized']:.4f}초였다. 출력·행·행동·자원 일치 여부는 {prof['parity']}, 사전 속도 기준 충족 여부는 {prof['speed_claim_supported']}다.",
        "",
        f"본 연구의 재읽기 엔진은 {v['reader']['reader']}이며 영어 PSM 6을 사용했다. 정답 문서의 저장소와 학습·라벨 획득 저장소를 분리했다. 미관측 양식 구분에는 고정한 레이아웃 추정 규칙을 사용했다. 사전학습 노출은 확인할 수 없다. 추가 코호트의 결과, 시드별 F1, 실패 건수, 행동 비용과 분모는 실행 ZIP에 수록했다. [VRDU 고정 릴리스](https://github.com/google-research-datasets/vrdu/tree/04a4df7ac5cc694e51c48115c03fe428f0e240cc) · [공식 채점기](https://github.com/google-research/google-research/tree/9394dfc803d4e8e501c66b353ba40c9db7309b78/vrdu)",
    ]
    lines.extend(
        [
            "",
            "## CPU와 GPU 실측",
            "",
            "| 장치 | 학습 문서 | 업데이트 | 토큰 | 훈련 초 | 가중치 자료형 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for device, pilot in v["pilots"].items():
        lines.append(
            f"| {device.upper()} | {len(pilot['train_documents'])} | {pilot['optimizer_updates']} | {pilot['nonpadding_tokens']:,} | {pilot['seconds']:.2f} | {pilot['parameter_dtype']} |"
        )
    lines.append(
        f"\n장비는 {v['resource_receipt']['device']}이며, PyTorch {v['resource_receipt']['torch']}, Transformers {v['resource_receipt']['transformers']}에서 본 실험을 실행했다. 위 계측은 각 장치에서 실제로 완료한 별도 학습으로, 36개 본 적합 수에서 제외했다."
    )
    lines.extend(
        [
            "",
            "## 평가 노출과 실패",
            "",
            "| 말뭉치 | 공식 미관측 양식 분할 | 보존 문서 | 원본 집단 | 추정 양식 | 과거에 관측한 양식에 속한 문서 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for c in (AD, REG):
        x = v["roster_audit"][c]
        lines.append(
            f"| {c} | {x['official_unseen_test']} | {x['strict_eligible']} | {x['duplicate_groups']} | {x['template_groups']} | {x['historical_template_exposure']} |"
        )
    lines.extend(
        [
            "",
            "아래는 시드 세 번을 합산한 v0 순편익 라우팅 주평가 기록이다. 실패한 추출 문서는 빈 예측으로 원래 분모에 포함했다.",
            "",
            "| 말뭉치 | 문서·시드 | 추출 실패 | 재읽기 시도 | 성공 상태 외 재읽기 | 검토 시도 | 미해결 검토 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in (AD, REG):
        totals = Counter()
        for s in SEEDS:
            totals.update(v["heldout_action_cost"][f"{c}/{s}/v0/predicted_net_benefit"])
        lines.append(
            f"| {c} | {totals['documents']} | {totals['failed_documents']} | {totals['crop_attempts']} | {totals['unsuccessful_crops']} | {totals['review_attempts']} | {totals['unresolved_reviews']} |"
        )
    lines.extend(
        [
            "",
            "## 나머지 공식 분할",
            "",
            "분할 사이에 같은 문서가 있을 수 있다. 각 행은 해당 분할에 한정한 보조 비교다.",
            "",
            "| 말뭉치 | 분할 | 문서 수 | C1 손실 차이 | C2 | C3 | C4 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for c in (AD, REG):
        for tag, stats in v["comparisons"][c]["secondary_cohorts"].items():
            effects = [f"{m:+.5f}" for m in stats["mean"]]
            lines.append(
                "| "
                + " | ".join(
                    [
                        c,
                        tag,
                        str(stats["documents"]),
                        *effects,
                        *(["해당 없음"] if len(effects) == 3 else []),
                    ]
                )
                + " |"
            )
    h = v["historical_replay"]
    vr = h["VERA"]
    rf = h["RFDI"]
    lines.extend(
        [
            "",
            "## 과거 실험 재현과 입력 검증",
            "",
            f"VERA의 저장 예측을 재집계했다. Ad-buy {vr[AD]['documents']}문서 {vr[AD]['fields']}필드에서 교정 {vr[AD]['fix']}건·악화 {vr[AD]['loss']}건, Registration {vr[REG]['documents']}문서 {vr[REG]['fields']}필드에서 교정 {vr[REG]['fix']}건·악화 {vr[REG]['loss']}건이었다. R-FDI의 CORD {rf['documents']}문서에서 AURC는 원시 신뢰도 {rf['AURC']['R0_raw_confidence']:.6f}, 기존 휴리스틱 {rf['AURC']['R1_current_heuristic']:.6f}, 학습한 위험 순위 {rf['AURC']['R4_best_learned']:.6f}였다. 이 수치는 과거 모델의 별도 재현값이다.",
        ]
    )
    for c, x in v["representation"].items():
        lines.append(
            f"\n{c}의 개발 자료는 {x['documents']}문서 {x['pages']}페이지다. OCR 단어 {x['words']:,}개 중 {x['owned_words']:,}개를 창에 한 번씩 배정했다. 학습 주석 필드 {x['train_gold_cells']:,}개 중 {x['train_aligned_cells']:,}개가 OCR 단어와 대응했다."
        )
    lines.extend(
        [
            "",
            "원자료는 실행 ZIP의 results/final, results/evaluations, results/fits, results/queries, results/matching, results/neural_profile 및 logs에 있다. 초기 CPU 기준선의 원시 입력·출력과 독립 재현은 cpu_reference_evidence.tar.gz에 있다. 체크포인트 해시와 모델 릴리스는 results/verified_final_summary.json 및 results/finish_freeze.json에 기록했다.",
        ]
    )
    return "\n".join(lines) + "\n"


def package_verified_results():
    verified = verify()
    out = BASE / "deliverables"
    out.mkdir(exist_ok=True)
    write(RES / "verified_final_summary.json", verified)
    md = out / "DocFlow_R_Final_Results_KO.md"
    md.write_text(report(verified), encoding="utf8")
    dest = out / "DocFlow_R_Final_Execution_Evidence.zip"
    temp = dest.with_suffix(".part")
    files = (
        list((BASE / "src").rglob("*.py"))
        + list(RES.rglob("*.json"))
        + list(RES.rglob("*.jsonl"))
        + [
            STORE / "registry.json",
            BASE / "cpu_reference_evidence.tar.gz",
            BASE / "inputs" / "catalog.json",
        ]
        + list((BASE / "protocol").glob("DocFlow_R_Final_Experiment_Design_KO.md"))
        + list((BASE / "protocol").glob("DocFlow_R_Experiment_Protocol_v1_1.json"))
        + list((BASE / "logs").glob("*.log"))
        + list((BASE / "checkpoints").glob("*.joblib"))
        + list((STORE / "reruns").rglob("*.json"))
    )
    seen = set()
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=5) as archive:
        for f in files:
            if not f.is_file():
                continue
            rel = f.relative_to(BASE).as_posix()
            if rel in seen or rel == "results/final_delivery_receipt.json":
                continue
            seen.add(rel)
            archive.write(f, rel)
        archive.write(md, md.name)
    with ZipFile(temp) as archive:
        assert archive.testzip() is None
    os.replace(temp, dest)
    write(
        RES / "final_delivery_receipt.json",
        {
            "report": str(md),
            "report_sha256": sha_file(md),
            "zip": str(dest),
            "zip_sha256": sha_file(dest),
            "zip_bytes": dest.stat().st_size,
            "verified_core_fits": 36,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    if parser.parse_args().check_only:
        missing = present()
        print(json.dumps({"missing_count": len(missing), "required_complete": not missing}))
    else:
        package_verified_results()
