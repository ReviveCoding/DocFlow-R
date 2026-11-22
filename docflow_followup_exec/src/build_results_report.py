"""Render the Korean experimental report directly from verified aggregate and document receipts."""
from pathlib import Path
from collections import Counter
from statistics import mean
from zipfile import ZipFile
import json,gzip,hashlib
P=Path(__file__).resolve().parents[1];R=P/"results";DEST=P/"release"
def get(n):return json.loads((R/n).read_bytes())
def gl(n):
    with (gzip.open(R/n,"rt",encoding="utf8") if n.endswith(".gz") else (R/n).open(encoding="utf8")) as f:return [json.loads(line) for line in f]
def h(b):return hashlib.sha256(b).hexdigest()
def f(x):return f"{x:.5f}"
def ci(x):return "["+", ".join(f"{n:+.5f}" for n in x)+"]" if x is not None else "정의되지 않음"
def loss(r):return f"{f(r['control'])} → {f(r['method'])}"
def compare(r):return f"{r['delta']:+.5f} {ci(r['interval_98_75'])}"
def n3(r):return f"{r['improved']} / {r['tied']} / {r['harmed']}"
def doc_roster(r):return f"{r['documents']} / {r['clusters']}"
def table(cols,rows):return "\n".join(["| "+" | ".join(cols)+" |","| "+" | ".join(["---"]*len(cols))+" |",*["| "+" | ".join(str(v) for v in r)+" |" for r in rows]])
def run():
    st=get("statistics.json");pw=get("power_scenarios.json");op=get("operating_audit.json");dt=get("development_diagnostics.json");ext=get("prospective_summary.json")
    live=get("service_measured.json");verification=get("execution_verification.json");prior=P.parent/"docflow_result_review/source"
    a=st["cell_oof"];b=st["names_oof"];r=st["row_oof"];q=st["label_oof"]["60"]["future"];arc=st["archived"];ad=st["service_quality"]["ad-buy-form"];reg=st["service_quality"]["registration-form"]
    damage=gl("row_damage.jsonl");se=get("label_summary.json")
    paragraphs=[]
    def put(s):paragraphs.append(s.strip())
    put("# DocFlow-R 후속 실험 결과\n\n2026년 11월 22일 · 미국 동부시간 · 광고 표 추출, 등록 이름, 행 복원, 라벨 선택 및 Windows 서비스")
    put(f"""광고 표에서 근거가 약한 셀을 비우는 방법은 개발용 CPU 추출기와 동결 신경망 모두에서 가중 손실을 낮췄다. 다만 CPU 개발 1,261개 정답 행 중 완전히 복원한 행은 208개에서 86개로 줄었다. 금액의 허위 출력을 억제한 효과와 설명을 과도하게 삭제한 비용을 함께 보아야 한다.

등록 이름은 과거에 채점했던 361개 Short Form에서 F1이 {f(arc['names']['control'])}에서 {f(arc['names']['method'])}로 상승했다. 반면 새 기관 묶음 {ext['predicted_groups']}곳의 2024년 문서 {ext['predicted']}건에서는 기존 규칙과 새 규칙이 모두 비어 있지 않은, 문서별로 완전히 동일한 이름·페이지·단어 위치를 냈다. 이 문서들에서 두 규칙은 어떤 공통 정답으로 채점해도 같은 F1을 얻는다. 실제 F1, 부재율과 두 규칙이 함께 틀린 비율은 독립 주석 전에는 알 수 없다.

문서별 행 간격을 보정한 알고리즘과 미래 학습 효과를 예측한 라벨 선택기는 각각의 단순 대조군을 이기지 못했다. 사전 기준에 따라 이 두 정책의 외부 확인 단계는 종료했다. 추가 GPU 학습은 0회다. Windows 서비스에서는 기존 가중치로 실제 추론했다.""")
    skipratio=live['pairs']['legacy/skip'];combined=live['pairs']['current/enhanced']
    put(f"""Windows 개발 환경에서는 영역 재읽기를 생략하자 기존 자동 교체 대비 블록 평균 p95가 {(1-skipratio['point'])*100:.1f}% 낮아졌고, 광고·등록 양쪽의 모의 검토 후 평균 손실도 줄었다. 새 셀·이름 정책의 p95 비율은 기존 구조 대비 {combined['point']:.3f} [95% 구간 {combined['ci95'][0]:.3f}, {combined['ci95'][1]:.3f}]로 사전 허용 상한 1.10을 충족했다. 두 비교는 다른 정책 효과를 측정한다.""")
    put("## 1. 비교 결과와 실험 범위")
    put(table(["주 비교","개발 대조군 → 제안법","차이와 98.75% 구간","판정"],[
        ["광고 셀 생성·선택",loss(a["C11"]),compare(a["C11"]),"개발 통과. 신규 광고 주문서에 대한 독립 성능 미측정"],
        ["등록 외국 의뢰인명",loss(b["N11"]),compare(b["N11"]),f"개발 통과. 신규 {ext['predicted']}문서의 예측 차이 0건"],
        ["기존 셀의 행 복원",loss(r),compare(r),"80문서 모두 동률. 개발에서 종료"],
        ["미래 효용 라벨 선택",loss(q),compare(q),"60개 필드 예산에서 손실 증가. 개발에서 종료"]]))
    put("""광고 지표는 원래 동결한 문서 가중 손실이다. 계약번호·총액·행별 금액 오류의 가중치는 3이며 누락·과다·치환을 포함한다. 허위 행을 많이 생성하면 손실이 1을 넘을 수 있다. 등록은 전체 TP·FP·FN을 합산한 micro F1이다. 위 차이는 모두 제안법에서 대조군을 뺀 값이다. 실용 우위의 사전 기준은 광고 구간 상한 < −0.01, 등록 구간 하한 > +0.02이다. 네 비교에 대한 98.75% 구간은 문서의 시드 평균을 취한 뒤 같은 양식·기관을 함께 20,000회 재표집했다. 개발·이미 노출된 자료에서 계산한 구간에는 독립 확인 등급을 부여하지 않았다. CPU 보조 141건은 문서 단위로 재표집했다. 3개 학습 시드 또는 고정 규칙의 단일 출력을 갖춘 12개 비교에 대해 사전 프로토콜의 별도 계산기로 20,000회 구간을 다시 계산했다. 보고값과의 차이는 1e−12 이내였다.""")
    put("""새 개발 분할은 고유 문서 218개다. 광고 적합 80개·38양식은 각 20개씩 4폴드, 획득 50개·25양식은 13/13/12/12개다. 등록 보조 적합 76개·52기관은 각 19개, Short Form 12개는 기관 하나씩 제외해 검증했다. 3개 중첩 기관을 보류한 폴드에서 보조 훈련 3·2·3건을 각각 제외했다. 광고의 15개 비어 있지 않은 훈련 폴드 조합마다 CPU 태거를 다시 적합했다. 이전 신경망의 30개 개발·20개 갱신 문서는 고정 예측에 대한 전이 점검이며 새로운 훈련 양식 분할로 간주할 수 없다.""")
    put("## 2. 광고 셀 추출과 완전 일치 행")
    ways=[("C00","현행 입력·행 정책"),("C01","기존 후보에서만 제약 선택"),("C10","후보 확장·종전 우선순위"),("C11","후보 확장·제약 선택"),("amount","행별 금액만 변경"),("desc","프로그램 설명만 변경")]
    rows=[]
    for k,name in ways:
        if k=="C00":rows.append([name,f(a["C11"]["control"]),f(st["neural"]["dev"]["C11"]["control"]),f(st["neural"]["refresh"]["C11"]["control"]),208]);continue
        rows.append([name,f(a[k]["method"]),f(st["neural"]["dev"][k]["method"]),f(st["neural"]["refresh"][k]["method"]),a[k]["perfect_after"]])
    put(table(["방법","CPU 양식 외 80문서","신경망 개발 30문서","신경망 갱신 20문서","CPU 완전 행 / 1,261"],rows))
    put(f"""기존 후보만 다시 고른 경우 CPU 손실은 {f(a['C01']['method'])}로 전체 후보를 고른 경우보다 약간 낮았다. 전체 정책에서 CPU {n3(a['C11'])}문서, 신경망 개발 {n3(st['neural']['dev']['C11'])}문서, 갱신 {n3(st['neural']['refresh']['C11'])}문서가 각각 개선 / 동률 / 악화였다. 강한 신경망 세 시드의 개발 손실 차이는 {compare(st['neural']['dev']['C11'])}, 갱신은 {compare(st['neural']['refresh']['C11'])}였다. 세 시드는 동일 문서의 반복이다. 개발 50개를 미관측 최종 시험으로 확대해석할 수 없다.""")
    put(table(["셀과 판정","분모","기존 후보","확장 후보"],[[name,ar["reach"][den],ar["original_reach"][j],ar["reach"][j]] for k,n in [("sub_amount","금액"),("program_desc","설명")] for ar in [st["candidate_reach"][k]] for j,den,name in [(2,0,n+" 값 도달"),(3,1,n+" 값·페이지·위치 도달")]]))
    put("""값·위치 도달은 같은 페이지, 필드 매처 일치, 상자 IoU ≥0.30을 만족하는 후보의 최대 일대일 대응이다. 두 열의 모든 정답 셀에 위치가 있었다. 금액은 후보를 만들 수 있는 범위가 크게 넓어졌지만 해당 후보를 정확한 행에서 선택하는 단계가 남았다.""")
    counts=dt["conditional_row_interaction"]["fit/all"]
    fr=[]
    for key,name in [("sub_amount","행별 금액"),("program_desc","프로그램 설명")]:
        for which in ("C00","C11"):
            v=counts[which]["cells"][key];fr.append([name,which,v['tp'],v['fp'],v['fn'],f"{v['tp']/v['predicted']:.1%}",f"{v['tp']/v['gold']:.1%}",f"{v.get('shortage',0)} / {v.get('excess',0)}"])
    put(table(["열","방법","행 대응 TP","FP","FN","정밀도","재현율","문서별 부족 / 과다 합계"],fr))
    fails=Counter();harms=Counter()
    for v in damage:fails.update(v['residual_first_stage']);harms.update(v['previously_correct_field_harms'])
    put(f"""전체 정책의 예측 행은 {a['C11']['pred_rows_before']:,}에서 {a['C11']['pred_rows_after']:,}개로 줄었다. 기존 완전 일치 행 중 {sum(v['perfect_still'] for v in damage)}개를 지켰고 {sum(v['perfect_lost'] for v in damage)}개를 잃었으며 새로 {sum(v['perfect_gained'] for v in damage)}개를 맞혔다. 이전에 맞았던 설명 셀이 새로 틀린 원인 중 {harms['program_desc|reachable_unselected']}개는 올바른 값과 위치의 후보를 선택하지 않은 경우, {harms['program_desc|no_spatial_candidate']}개는 위치 요건 미충족, {harms['program_desc|selected_wrong_row_or_competing_duplicate']}개는 행 또는 같은 값 후보 사이의 경쟁이었다. 이전에 맞은 금액의 훼손은 올바른 후보 미선택 {harms['sub_amount|reachable_unselected']}개, 행 또는 중복 경쟁 {harms['sub_amount|selected_wrong_row_or_competing_duplicate']}개였다. 정답 대조에는 헝가리안 행 매칭을 사용했으므로 이 분류를 인과 효과로 읽을 수는 없다.""")
    put("""## 3. 이미 노출된 문서에서의 회귀 점검""")
    rows=[]
    for key,name in [("mixed","신경망 혼합"),("strict","신경망 엄격한 기존 미관측"),("known","신경망 기관측"),("cpu141","별도 CPU 태거 전체"),("cpu19","별도 CPU 태거 저유사도")]:
        v=arc[key];rows.append([name,doc_roster(v),loss(v),compare(v),n3(v),f"{v['perfect_before']:,} → {v['perfect_after']:,} / {v['gold_rows_with_seeds']:,}"])
    put(table(["광고 자료","문서 / 재표집 묶음","가중 손실","차이와 98.75% 구간","개선 / 동률 / 악화","완전 행 / 정답 행"],rows))
    put("""기존 혼합 255건에 엄격한 30건·기관측 94건이 포함된다. 별도 CPU 141건에 저유사도 19건이 포함된다. 신경망 행 분모는 시드 세 번의 합계다. 개발 후 제안 정책을 봉인하고 이전에 채점한 대조군 캐시를 그대로 사용했다. 금액·설명 선택의 순이익은 엄격한 30문서에서 감소했고 구간이 0에 걸쳤다. 실험군에 다른 형태의 저손실 문서가 많이 포함되어 생긴 평균을 미관측 성능으로 볼 수 없다.""")
    sol=get("support_and_seed_audit.json")["seed"]
    seedrows=[]
    for seed,rec in sol.items():
        seedrows.append([seed,*[f"{rec[k]['method']-rec[k]['control']:+.5f}" for k in ("dev","refresh","archived_mixed","archived_strict","label")]])
    put(table(["시드","신경망 개발 Δ","갱신 Δ","기존 혼합 Δ","기존 엄격 Δ","미래 라벨 Δ"],seedrows))
    put("세 시드 모두 광고 개발·갱신·기존 혼합에서 셀 처리 손실이 줄었다. 기존 엄격 30건은 시드 41에서 반대로 손실이 증가했다. 라벨 선택기의 점수는 세 시드 모두 해당 바깥 폴드 대조군보다 나빴다.")
    put("## 4. 등록 이름과 새 자료의 결과")
    nv=arc["names"]
    put(table(["집단과 방법","문서 / 기관","답 있음 / 없음","TP / FP / FN","micro F1","부재 오출력"],[
        ["개발 현행 다중행","12 / 12","10 / 2","7 / 5 / 3",f(b["N11"]["control"]),"2 / 2"],["개발 빈 답+종료","12 / 12","10 / 2","7 / 4 / 3",f(b["N11"]["method"]),"1 / 2"],
        ["기존 외부기관 현행","361 / 129","341 / 20","305 / 56 / 36",f(nv["control"]),"20 / 20"],["기존 외부기관 빈 답+종료","361 / 129","341 / 20","306 / 49 / 35",f(nv["method"]),"14 / 20"],["신규 2024년 FARA 최종 독립 주석 명단",f"{ext['blind_docs']} / {ext['blind_groups']}","미주석","미산정","미산정","미산정"]]))
    put(f"""개발 12기관에서 한 줄 규칙의 F1은 {f(b['N_line']['method'])}였다. 빈 답 규칙만 적용한 경우 {f(b['N10']['method'])}, 답변 종료만 적용한 경우 {f(b['N01']['method'])}였다. 값 있는 기존 정답을 훼손한 경우는 0/7이다. 과거 361건에서는 새로 1건을 맞히고 기존 정답 305건을 모두 보존했다. F1 상승은 {100*nv['delta']:.2f}%p, 98.75% 구간은 [{100*nv['interval_98_75'][0]:.2f}, {100*nv['interval_98_75'][1]:.2f}]%p였다. 사전 실용 기준인 구간 하한 +2%p와 운영 기준인 자연 표본 부재 30건에 미달했다.""")
    ssup=get("support_and_seed_audit.json");nsv=ssup['names']
    put(f"""부재 오출력 감소를 기관별로 따로 재표집했다. 개발에서는 부재가 2기관뿐이라 20,000회 중 {nsv['development']['absent_paired_delta_cluster']['undefined']:,}회에 부재 문서가 한 건도 없었다. 해당 구간은 미정으로 두었다. 과거 표본에는 부재 20건이 13기관에 분포했고, 오출력률 차이는 −30.0%p, 기관 재표집 98.75% 구간 [−72.7, 0.0]%p였다. 유지된 양성 정답은 115기관의 305건이다. 문서 독립을 가정한 보조 이항 95% 구간은 훼손 0/305에 대해 [0, 1.20]%, 작은 개발 0/7에는 [0, 40.96]%다.""")
    forms=op['name_by_source_form'];rows=[]
    for form,label in [("Short-Form","Short Form"),("Amendment","Amendment"),("Dissemination Report","Dissemination Report")]:
        for key,alias in [("registrant_name","등록 주체"),("foreign_principle_name","외국 의뢰인")]:
            x=forms[form+"/"+key];rows.append([label,alias,x["docs"],x["present"],x["available"],x["reachable"]," / ".join(str(x[k]) for k in ("tp","fp","fn")) if "tp" in x else "후보 감사"])
    put(table(["원래 양식","역할","문서","값 있음","후보 생성","후보에 정답 있음","보조 OOF TP / FP / FN"],rows))
    put("""OCR 문구로 양식을 고른 결과, 개발 Short Form 12건 중 2건은 Amendment로 분류됐고 실제 Amendment 50건 중 2건은 Dissemination으로 분류됐다. Amendment의 등록 주체명은 정답이 있는 50건 중 4건에서만 후보에 정답이 있었다. 이 조건에서는 순위 조정보다 표제·열·역할에 맞는 후보를 생성하는 작업이 먼저다. Short Form 등록 주체명은 12개 중 9개에서 정답 후보가 있었다.""")
    cnt=ext["source_rule_counts"];rd=ext["reader"]
    put(f"""미 법무부 2024년 Short Form {ext['year_frame']:,}건에서 과거 기관명과 등록번호의 별칭 연결로 {ext['previous_excluded']}건을 제외했다. 적격 PDF {ext['downloaded']}건을 모두 받아 원본 해시와 과거 1,915개 OCR을 대조했다. 단어 2~3그램 코사인 ≥0.975, 단어 수 비율 ≥0.92인 근접 중복 {ext['status']['near-duplicate']}건을 제외했다. {ext['predicted']}건·{ext['predicted_groups']}기관에서 두 정책의 예측을 봉인했다. 이후 정답 없이 전체 문서 쌍에 대해 근접 관계의 연결 성분을 재계산했다. 과거 OCR에 연결된 문서는 {ext['old_linked']}건, 신규 자료 내 중복으로 제외한 문서는 {ext['within_component_duplicates']}건이다. 처음에 예측을 보존한 {ext['predicted']}건 중 {ext['transitive_extra_exclusions']}건이 다른 문서를 거쳐 같은 중복 묶음으로 연결되어, 최종 독립 주석 명단은 {ext['blind_docs']}문서·{ext['blind_groups']}기관이다. 이 문서의 최초 예측도 감사 원장에 보존했다. PyMuPDF 단어를 사용한 페이지는 {rd['reader_pages']['pymupdf_words']:,}개, 영어 Tesseract PSM 6·144dpi 대체 경로는 {rd['reader_pages']['tesseract_eng_psm6_144dpi']}개다. 최초 기관당 한 문서의 145개 성공 예측은 OCR 해시를 대조해 재사용했다. 최초 TSV 판독 실패 3건은 추론 경로를 수리해 모두 복구했다.

동결 후 입력만 감사했다. {cnt['target_family_available']}건에서 정해진 이름 후보를 만들었고 빈 답 규칙 발동 {cnt['blank_rule']}건, 답 끝을 줄인 경우 {cnt['stopped_shorter']}건이었다. 두 정책은 {cnt['output_equal']}/{ext['predicted']}건에서 출력 전체가 같았고 모든 문서에 비어 있지 않은 값을 냈다. 이 집단에서는 채점 가능한 어떤 공통 정답을 사용해도 두 F1의 차이는 0이다. 실제 부재가 있다면 두 정책 모두 그 문서에 값을 과다 출력했다. 자연 부재의 수, 절대 F1, 근거가 가리키는 이름의 정확성을 검증할 독립 정답은 없다. 이름 후보는 첫 페이지 문항에서 추출하므로 첨부 페이지에만 있는 답의 복원 여부 역시 미검증이다. 프로그램이 출력한 문자열을 정답으로 사용할 수 없다.""")
    put("""광고는 FCC 공식 카탈로그와 방송국 공개파일 API의 원문 요청이 HTTP 403이었다. 2024년 주문서가 검색 색인에 남은 WATL·WSWB도 원 PDF 수집을 검증할 수 없었다. Internet Archive의 등록된 시기·종류 질의에서는 적격 자료가 나오지 않았고, 공개 GitHub 아카이브의 마지막 갱신은 2017년이었다. 독립 광고 원문·엄격 신규 양식·채점 문서 수는 각각 0이다. 기존 VRDU나 다른 연도 광고를 이 자리에 넣지 않았다.""")
    put("## 5. 행 적응과 동일 계산량 라벨 선택")
    put(f"""원래 신경망 행, 높이, 세로 겹침, 금액 앵커, 행 간격, 공통 열 위치, 과거 양식 보정, 공통 위치와 행 간격 결합을 경쟁시켰다. 안쪽에서 네 번 모두 원래 행이 선택됐고 수축 강도는 2였다. 다른 쪽 행 블록의 앵커 쌍이 3개 이상이고 신뢰도와 분산 조건을 만족하면 해당 문서의 위치차를 반영했다. 전체 80문서 중 {r['active_documents']}문서에서 계산을 적용했고 {r['eligible_blocks']}개 적격 블록 중 {r['active_blocks']}개에서 발동했다. 셀의 텍스트·좌표·단어 ID·신뢰도 다중집합은 모든 비교에서 일치했다. 기본과 수축의 손실은 {f(r['control'])}로 같았고 완전 행도 각각 {r['perfect_before']}/1,261개였다.

셀 선택의 효과가 있는 조건에서 옛 셀·새 셀 × 현행 행·수축 행을 추가로 조합했다. CPU 80문서와 신경망 개발·갱신 50문서의 세 시드 모두에서 수축이 추가로 바꾼 셀 배정은 0건이었다. 앵커 통계가 계산된 횟수와 실제로 다른 행을 출력한 횟수를 구분했다. 희소 행, 여러 줄 설명, 다중 페이지 하위군의 대응 손실과 셀 수는 development_diagnostics.json에 있다.""")
    br=[]
    for K in ("20","40","60"):
        v=st["label_oof"][K]["future"];br.append([K,loss(v),compare(v),n3(v)])
    put(table(["유효 필드 예산","기존 선택기 → 미래 효용","차이와 98.75% 구간","개선 / 동률 / 악화 문서"],br))
    put(f"""각 바깥 폴드에서 세 시드가 같은 문서·토큰·업데이트 기회를 처리했고, 채운 필드 감독만 바꿨다. 주 예산은 모든 군 60회 시도·60개 유효 필드였다. 실제 값 없음도 확인한 감독에 포함된다. 시드 17·41·73 각각에서 같은 질의 ID를 숨긴 연속 학습군도 실행했다. 가림군과 공개군의 문서 평균 손실은 {loss(st['label_masked_vs_future'])}, 차이는 {compare(st['label_masked_vs_future'])}였다. 바깥 폴드 대조군은 즉시 이득 추정 1회, 무작위 3회였고 전체 개발에서 고정한 대조군은 무작위였다.

실제 단일 필드 라벨을 가리거나 공개한 2,160회 대응 갱신 중 다른 양식의 손실을 줄인 경우는 8회, 동률 2,030회, 늘린 경우 122회였다. 감독은 기존 BIO 후보의 필드별 토큰·존재 점수를 바꿨다. 즉시 이득 대조군은 이 CPU 학습 단위에서 적합한 필드 손실 감소 근사값이다. 이 결과로 R3 신경망 재학습이나 원래 슬롯 라우터의 성능 차이를 추정할 수 없다.""")
    aq=ssup["query"]["future"];masked=ssup["query"]["masked"]
    put(f"""주 예산의 4폴드·3시드에서 미래 선택기에 감독을 공개한 횟수는 {aq['attempts']}회다. 값이 있는 필드 {aq['has_value']}회와 부재 확인 {aq['confirmed_absent']}회였고 양성 토큰 감독은 {aq['positive_tokens']:,}개였다. 같은 ID를 가린 군의 공개 양성 토큰은 {masked['positive_tokens']}개였다. 반복 폴드·시드 간 같은 문서를 다시 사용하므로 이 합계를 고유 답변 수로 해석할 수 없다.""")
    rows=[]
    for arm,name in [("pair","셀 쌍"),("whole_row","기존 후보의 한 행")]:
        for price in ("0.5","1.0","2.0","4.0"):
            v=st["relation_cost"][arm][price];rows.append([name,price,f(v["method"]),compare(v),f"{v['resolved']:,} / {v['attempts']:,}",f"{v['supervised_pairs']:,}"])
    put(table(["관계 주석 단위","필드 대비 가정 비용","평균 손실","필드 기준 대비 차이와 구간","해결 / 시도","감독 셀 쌍"],rows))
    put("""예산은 각 경우 60필드 상당, 결과는 4폴드·3시드다. 셀 쌍 가격이 필드의 절반일 때 가장 큰 이득이 나왔지만 구간에 0이 포함됐다. 한 행을 묻는 실험은 기존 후보 사이에서 같은 행인지 감독한다. 누락된 셀을 사람이 새로 작성한 경우까지 대표할 수 없다. 실제 작업자·30분 시행·공수 절감률은 미측정이다.""")
    put("## 6. 재읽기·검토 품질과 Windows 서비스")
    rr=[]
    for c,name in [("ad-buy-form","광고"),("registration-form","등록")]:
        x=st["service_quality"][c];ev=x["events"]
        rr.append([name,x["legacy/skip"]["documents"],f(x["legacy/skip"]["control"]),f(x["legacy/skip"]["method"]),f(x["legacy/gate"]["method"]),f"{ev['crop_attempts']} / {ev['changed']} / {ev['accepted']}",ev["review"]])
    put(table(["개발 문서","고유 문서","기존 OCR 교체","재읽기 생략","근거·양의 순편익 조건부 채택","재읽기 시도 / 유효 변경 후보 / 채택","모의 검토"],rr))
    put(f"""원래 방법을 재생한 59문서×3시드 177건의 점수는 모두 기존 캐시와 일치했다. 양수 이득이 있었던 학습 예시는 광고 363개 중 1개, 등록 257개 중 1개였다. 개발에서 조건부 채택한 OCR 변경은 0개여서 생략군과 같은 손실이었다. 변경 채택 정확률의 분모도 0이다. 검토 대상을 그대로 두고 읽은 셀과 이름 정책까지 적용한 비교는 광고 {loss(ad['current/enhanced'])} ({compare(ad['current/enhanced'])}), 등록 {loss(reg['current/enhanced'])}였다. 이 등록 서비스 표본은 Amendment와 Dissemination으로, 신규 Short Form의 정확도를 설명하지 않는다.

광고 3시드에서 새로운 비어 있지 않은 슬롯값 53개 중 53개의 문자열·단어 ID·페이지·상자가 원 OCR과 일치했고 기존 문자열을 제거한 슬롯은 311개였다. 운영 시드 17에서는 바뀌어 새로 출력한 값 20/20개가 일치했다. 등록 서비스 표본의 변경 슬롯은 0개였다. 이 검사는 값의 원문 연결을 평가한다. 그 값이 정답인지는 별도 품질 지표로 측정한다.""")
    ris=[]
    for c,alias in [("ad-buy-form","광고"),("registration-form","등록")]:
        for typ,label in [("raw","원시"),("calibrated","보정")]:
            vs=[op["risk"][c+"/"+str(s)][typ] for s in (17,41,73)]
            ris.append([alias,label,vs[0]["n"],*(f(mean(v[z] for v in vs)) for z in ("brier","ece_10","aurc"))])
    put(table(["말뭉치","오류 확률","시드당 적격 슬롯","Brier","ECE 10구간","AURC"],ris))
    put("""같은 90회 광고 검토에서 최초에 틀린 슬롯을 선택한 횟수는 무작위 10, 원시 신뢰도 38, 보정 오류위험 48, 예측 순편익 39였다. 세 시드에 걸친 최초 적격 오류는 1,586개다. 등록은 같은 87회 검토에서 각각 10·25·25·23건, 최초 적격 오류 70개였다. 검토 정답은 이미 관측된 개발 주석을 사용하는 모의 검토다. 실사용자의 정정 성공이나 소요시간으로 환산할 수 없다.""")
    arms=[("legacy","기존 자동 교체"),("gate","근거 조건부 교체"),("skip","영역 재읽기 생략"),("current","기존 셀·이름 + 근거 게이트"),("enhanced","새 셀·이름 + 근거 게이트")]
    metrics=[]
    for k,name in arms:
        v=live["arms"][k];metrics.append([name,v["requests"],f"{v['parity_matches']} / {v['requests']}",*(f"{v[key]:.3f}" for key in ("cold_mean","p50","p95","p99","mean_block_p95")),f"{v['cpu_process_median_seconds']:.3f}"])
    put(table(["실서비스 경로","계측 요청","오프라인 일치","첫 요청 평균(초)","p50(초)","p95(초)","p99(초)","블록 p95 평균(초)","중앙 프로세스 CPU초"],metrics))
    measured=[]
    for key,title in [("legacy/gate","기존 교체 → 근거 조건부"),("legacy/skip","기존 교체 → 읽기 생략"),("skip/gate","읽기 생략 → 근거 조건부"),("current/enhanced","기존 구조 → 새 구조")]:
        v=live["pairs"][key];measured.append([title,f"{v['point']:.4f}",f"[{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]","충족" if v["latency_pass"] else "미충족"])
    put(table(["블록 평균 p95 비교","제안 / 대조","대응 95% 구간","상한 ≤1.10"],measured))
    cross=live["independent_linux_offline"];cm=sum(v["matches"] for v in cross.values())
    put(f"""Windows 내 독립 오프라인 비교와 별도로, Linux에서 동결 R3 예측과 재읽기 캐시로 문서 59개×다섯 정책의 직렬화 해시 295개를 복원했다. 이 해시 집합과 Windows 10블록 응답은 {cm:,}/{live['measured_requests']:,}건 일치했다. 재읽기를 생략했을 때와 근거 게이트를 적용했을 때 개발 손실은 두 말뭉치 모두 같았다. 이 두 정책의 지연 차이는 표의 ‘읽기 생략 → 근거 조건부’에 해당한다.""")
    e=live['arms']
    put(f"""실제 계측 요청에서 기존 자동 교체군과 근거 게이트군은 각각 {e['legacy']['actions']['physical']}회와 {e['gate']['actions']['physical']}회 영역 OCR을 호출했고 생략군은 0회였다. 기존군은 변경 후보 {e['legacy']['actions']['changed']}개를 자동 교체했고 근거 게이트군의 자동 교체는 {e['gate']['actions']['accepted']}개였다. 모든 군의 모의 검토 대상은 문서별로 같았다. 통합 정책의 전체 요청을 한데 모은 p95와 블록별 p95의 평균은 서로 다른 통계량이다. 사전 허용치 판정은 블록별 p95 평균의 비율을 사용했다.""")
    inter=sum(v['interrupted_blocks'] for v in live['arms'].values())
    put(f"""동일한 Windows 장비·시드 17의 동결 가중치로 각 정책을 새 프로세스에서 실행했다. 59문서를 블록마다 같은 순서로 섞어 동시성 1의 로컬 HTTP로 호출했다. 3군 및 통합 2군 실험은 각각 10블록이다. 세 군 실험은 정순·역순에서 조건부 채택을 가운데에 두었고, 두 군 실험은 각 정책을 먼저 5회씩 실행했다. 별도 첫 요청 50건 및 워밍업 150건을 제외한 {live['measured_requests']:,}건 중 오프라인 예상 출력과 일치한 수는 {verification['windows_api_matching']:,}건이다. 각 블록은 59건을 모두 반환했다. 장치 중단 표시가 있는 군·블록은 {inter}개다. 첫 요청은 새 서비스 프로세스 시작 후의 값이며 운영체제 파일 캐시까지 비웠다는 의미는 없다. 비율 구간은 종속성을 유지해 10블록을 10,000회 재표집했다. CPU초는 HTTP 처리 프로세스 기준이며 외부 Tesseract 자식 프로세스는 포함되지 않는다. 시뮬레이션이나 과거 R3의 지연을 이번 실측에 합치지 않았다.""")
    ctx=live["machine"];sens=live["nonoverlap_sensitivity"];s1=sens["legacy/gate"];s2=sens["current/enhanced"]
    put(f"""사용 장치는 {ctx['gpu_model_driver_memory']}, PyTorch {ctx['packages']['torch']}, Transformers {ctx['packages']['transformers']}, PyMuPDF {ctx['packages']['PyMuPDF']}였다. 초기 Windows 블록 일부에서 같은 프로젝트의 공개 문서 수집·OCR도 CPU를 사용했다. 해당 작업의 파일시각 범위와 겹치지 않은 블록만 남긴 보조 분석에서 기존 OCR 교체 대비 근거 게이트의 p95 비율은 {s1.get('point',float('nan')):.3f} ({len(s1['blocks'])}/10블록), 기존 구조 대비 새 구조의 비율은 {s2.get('point',float('nan')):.3f} ({len(s2['blocks'])}/10블록)였다. 주 판정은 전체 대응 블록을 사용했다. 이 보조 분석은 기기의 모든 백그라운드 부하를 계측한 결과는 아니다.""")
    short=get("short_form_service.json")
    sh=short["arms"];cl=short["ci95"]
    put(f"""Windows 59문서에 없는 Short Form 경로는 Linux CPU의 실제 로컬 HTTP 서비스로 따로 시험했다. 과거 개발 12기관의 고정 OCR에서 이름을 추출하는 경로를 10개 대응 블록, 새 프로세스, 동시성 1로 측정했다. 워밍업 제외 240/240건에서 오프라인 출력과 일치했고 매 블록 같은 1문서에서 두 정책의 출력이 달랐다. p95는 {1000*sh['old']['p95']:.2f}ms에서 {1000*sh['new']['p95']:.2f}ms, 블록 p95 비율은 {short['point']:.3f} [95% 구간 {cl[0]:.3f}, {cl[1]:.3f}]였다. 이 짧은 분기 경로의 95% 상한은 1.10을 넘었다. 여기에 PDF OCR이나 신경망 시간이 포함되지 않으므로 Windows 종단 계측과 합산할 수 없다.""")
    with ZipFile(P/"device/ancillary.zip") as z:times=json.loads(z.read("standalone_rereads.json"));aud=json.loads(z.read("r3_live_audit.json"))
    docs=times["runs"];vs=[r['ocr_seconds'] for r in docs if r['physical'] and r['ocr_seconds'] is not None]
    import numpy as np
    put(f"""전용 빈 OCR 캐시에서 같은 시드의 영역 재읽기를 따로 실측했다. 요청 필드 {len(docs)}개 중 실제 엔진 호출은 {sum(v['physical'] for v in docs)}회, 원본 실행 상태 일치는 {sum(v['matches_reference_state'] for v in docs)}/{len(docs)}개였다. 실제 호출의 누적 엔진 시간은 {sum(vs):.2f}초, 중앙값 {np.median(vs):.3f}초, p95 {np.quantile(vs,.95):.3f}초다. 이 별도 측정은 HTTP 블록에 합산하지 않았다. 장치 리더는 {times['version']} · eng PSM 6이고 과거 별도 CPU 기준선은 Tesseract 5.5.0 · eng PSM 6이다.""")
    tm=ssup['timing_seconds']
    put(f"""Linux CPU 영수증의 실제 벽시계 시간은 입력 준비 {tm['input_receipt']:.2f}초, 셀 선택 단계 {tm['cell_summary']:.2f}초, 행 실험 {tm['rows_summary']:.2f}초, 등록 규칙 {tm['reg_summary']:.2f}초, 동결 신경망 출력 재생 {tm['neural_summary']:.2f}초였다. 15개 CPU 태거의 적합 시간 합계는 {tm['sum_15_cpu_fit_seconds']:.2f}초, 12개 단일 라벨 회전 작업의 합계는 {tm['sum_12_singleton_rotation_seconds']:.2f}초다. 병렬 단계의 합계는 연구 전체 경과시간으로 사용하지 않았다.""")
    put("## 7. 원래 성과, 연구 판정 및 재현")
    put(table(["원래 R3 광고 주 비교","손실 차이","98.75% 구간","기존 판정"],[
        ["C1 즉시 라우팅 대 보정 위험","−0.00574","[−0.01663, +0.00538]","우월성 미확정"],
        ["C2 선택기 대 불확실성 경계","−0.01031","[−0.02124, +0.00094]","유효 라벨 예산 불일치"],
        ["C3 업데이트 대 초기 모델","−0.00989","[−0.03615, +0.01671]","우월성 미확정"],
        ["C4 추가 라벨 대 가린 연속 학습","+0.00053","[−0.01187, +0.01552]","우월성 미확정"]]))
    put("""R3 DF-00~DF-08은 별도로 완료된 실험이다. 36개 본 적합의 가중치 SHA-256을 원장과 대조했다. 본 적합의 업데이트 31,659회, 누적 훈련 5.67시간이다. 별도 장치 계측은 CPU 8문서·16업데이트·7,092토큰·740.3188815초, GPU 8문서·16업데이트·7,066토큰·11.5153074초이며 순서와 토큰이 달라 동일 입력 속도비로 제시하지 않는다. 과거 등록 보조 278문서에서는 업데이트 효과 C3가 −0.05881 [−0.06874, −0.04882]였고 278문서 모두 과거에 등장한 양식이었다. 데이터·체크포인트와 해당 주장의 범위를 보존했다. [R3 최종 보고서](docs/results-ko.md)""")
    x=live['pairs']['current/enhanced'];lat="충족했다" if x['latency_pass'] else "충족하지 못했다"
    put(f"""동결 정책으로 입증한 기술적 성과는 원문에 연결된 변경, 같은 문서·행동의 API 재현, 셀 생성과 선택 각각의 이득·손해 분리다. 광고 운용 후보의 지연 기준은 {lat}. 설명의 재현율과 완전 행이 감소해 완전한 계약 행이 필요한 업무에는 배포 근거가 부족하다. 금액 열은 허위 양성을 줄이면서 CPU 개발의 정답 수를 지켰으므로, 금액 명세 검증처럼 허위 경보 자체가 비용인 업무에서 검토할 근거가 있다. 사람 검토시간이나 운영 비용의 향상은 측정하지 않았다.

다른 행에서 추정한 기하 수축과 단일 라벨의 타 양식 미래 효용은 시험 가능한 연구 가설이었다. 이번 구현에서 기하 조건은 행 배정을 바꾸지 않았고 필드 라벨은 고정된 기존 후보의 값을 약하게만 바꿨다. 두 방법의 우월성이나 학계 최초성은 입증되지 않았다. 다음 수정을 판단할 때 광고는 기존에 맞던 설명을 지키는 행 단위 조건과 정답이 거의 없는 설명 후보 생성을, 등록은 새 양식에서도 실제로 발동하는 답란 판별을 따로 검증할 필요가 있다. 현재의 잠긴 정책은 이 분석으로 변경하지 않았다.""")
    put(f"""계획 검정력은 가정한 대립 효과에서 그룹 크기마다 임계값용 2,400회와 모의 연구 2,400회로 추정했다. 80%를 처음 넘은 격자는 광고 CPU {pw['AD_CELLS_cpu']['first_grid_at_80pct']:,}양식, 신경망 재생 {pw['AD_CELLS_neural_replay']['first_grid_at_80pct']}양식, 등록 12기관 분산을 사용한 경우 {pw['REG_NAMES_twelve_orgs']['first_grid_at_80pct']}기관이었다. 자료와 양성·음성 구성에 따라 크게 바뀐다. 실제 등록 창구에서 확보한 148기관은 모의 목표에 미달했고, 그 문서에서 두 규칙의 출력이 완전히 같았다.""")
    put("""실행 ZIP의 README_KO.md와 SHA256SUMS에 재현 명령과 파일 해시가 있다. results/policy_freeze.json은 개발 분할·소스·가중치를, label_use.jsonl.gz는 질의와 실제 업데이트의 연결을, archived_prediction_freeze.json은 노출 자료 재생 전에 동결한 예측을 담는다. device/service.zip은 50개 Windows 군·블록 원장, device/ancillary.zip은 원본 체크포인트 재감사와 실제 영역 OCR 시간, device/natural.zip, activation.zip, exposure.zip은 신규 문서 원본 해시·봉인 예측·규칙 발동·전체 중복 연결 성분을 담는다. 주석자는 device/blind_annotation_kit.zip의 A.zip 또는 B.zip만 받도록 분리했다. 두 독립 주석과 별도 조정자, 작업자 시간 기록은 확보하지 못해 신규 정답을 사용한 채점은 0회다.

자료 출처는 [VRDU 고정판](https://github.com/google-research-datasets/vrdu/tree/04a4df7ac5cc694e51c48115c03fe428f0e240cc), [미 법무부 등록 문서 원목록](https://efile.fara.gov/bulk/zip/FARA_All_RegistrantDocs.csv.zip), [FCC 공개 파일](https://publicfiles.fcc.gov/), [사전 확정한 후속 설계](docs/results-ko.md)이다.""")
    DEST.mkdir(exist_ok=True);(DEST/"DocFlow_R_Followup_Experimental_Results_KO.md").write_text("\n\n".join(paragraphs)+"\n",encoding="utf8")
if __name__=="__main__":run()
