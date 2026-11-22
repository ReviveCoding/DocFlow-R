"""Create separate, prediction-free annotation packs from an official, frozen FARA frame."""
import csv,hashlib,io,json,random,zipfile
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def csvb(head,rows):
    s=io.StringIO(newline="");w=csv.writer(s,lineterminator="\n");w.writerow(head);w.writerows(rows);return s.getvalue().encode("utf-8-sig")
def zipb(m):
    s=io.BytesIO()
    with zipfile.ZipFile(s,"w",zipfile.ZIP_DEFLATED) as z:
        for key,val in m.items():
            entry=zipfile.ZipInfo(key,(2026,11,22,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;z.writestr(entry,val)
    return s.getvalue()
def main():
    with zipfile.ZipFile(ROOT/"device/natural.zip") as z:
        path="prospective_natural/"
        frame=json.loads(z.read(path+"frame.json"));downloads=json.loads(z.read(path+"downloads.json"));preds=json.loads(z.read(path+"predictions_private.json"));ready=json.loads(z.read(path+"blinded_queue.json"));receipt=json.loads(z.read(path+"unlabeled_receipt.json"))
        assert receipt["predictions_sha256"]==sha(z.read(path+"predictions_private.json")) and receipt["queue_sha256"]==sha(z.read(path+"blinded_queue.json"))
    assert set(r["id"] for r in frame["eligible"])==set(r["id"] for r in downloads)
    results={r["id"]:r["status"] for r in preds}; queue={r["id"] for r in ready}
    assert queue=={i for i,s in results.items() if s=="predicted"}
    with zipfile.ZipFile(ROOT/"device/exposure.zip") as z:
        exposure=json.loads(z.read("exposure_components.json"))
    allowed=set(exposure["natural_representatives"])
    assert allowed<=queue and set(exposure["old_linked_documents"])|set(exposure["within_component_duplicates"])|allowed=={r["id"] for r in downloads}
    members=[];blocks=Counter()
    for r in downloads:
        status=results.get(r["id"],r["status"]);blocks[status]+=1
        if status in ("near-duplicate","within-pdf-duplicate","previous PDF"):continue
        if status not in ("predicted","failed","download_failed"):raise ValueError(status)
        if r["id"] in allowed:members.append(r)
    group_n=len({r["group"] for r in members})
    # Expose no method outputs, reading failure flags, group-level effects, or sampled outcome strata.
    rows=[[r["id"],r["url"],r.get("pdf_sha256","")] for r in members]
    src=csvb(["document_id","official_pdf_url","pdf_sha256"],rows)
    roles={
    "A":"독립 주석자 A",
    "B":"독립 주석자 B",
    "C":"불일치 조정자"}
    guide="""# FARA Short Form 주석 지침

배정받은 문서의 외국 의뢰인명과 등록 주체명 두 필드를 기록합니다. 미국 법무부의 공개 원본만 사용합니다. 모델 출력, 다른 사람의 주석, 실험 요약을 열람하지 않습니다. 기관 메타데이터로 답을 추정하지 않습니다.

foreign_principle_name은 양식의 외국 의뢰인 기재란에 실제로 적힌 이름을 가리킵니다. 이 철자는 기존 VRDU 평가기의 키입니다. registrant_name은 해당 양식에서 등록 주체로 명시한 이름입니다. 서명자나 주소만 보이는 경우 이름으로 채우지 않습니다. 각 필드에 present, absent, unreadable 중 하나를 기록하고 판단 근거가 있는 문항 번호·페이지와 원문을 기록합니다. 여러 이름·여러 줄은 순서대로 모두 옮깁니다. 실제로 빈 답란과 판독 불가를 구별합니다. 페이지는 1부터, 상자는 왼쪽 위 원점의 0~1 비율 [x0,y0,x1,y1]입니다. 여러 근거는 JSON 배열에 순서대로 기록합니다.

작업자란에는 가명을 사용합니다. 시작과 종료 시각에는 시간대가 있는 ISO 8601 형식을 씁니다. elapsed_seconds에는 실제 주석 시간만 기입합니다. 동일 파일은 SHA-256으로 확인합니다. 원본을 열 수 없거나 양식 부적격이면 사유를 적고 문서 ID를 보존합니다. 모든 필드를 완료한 뒤 파일을 봉인하고 처음으로 비교합니다. 독립 주석자는 서로의 자료를 받지 않습니다. 조정자는 불일치 원문과 두 봉인 주석을 받고 자기 결정을 별도로 남기며, 모델 출력은 받지 않습니다. 빈 양식과 계획한 시간은 실험 결과가 아닙니다.
"""
    kits={}
    for role in roles:
        q=members.copy();random.Random(20261122+ord(role)).shuffle(q)
        fields=["foreign_principle_name","registrant_name"]
        head=["document_id","field","state","verbatim_values_json","question_and_page","normalized_boxes_json","eligibility_or_issue","annotator_id","started_at","finished_at","elapsed_seconds"]
        if role=="C":head+=["disagreement_kind","rationale"]
        lines=([r["id"],field]+[""]*(len(head)-2) for r in q for field in fields)
        kits[role+".zip"]=zipb({"README_KO.md":("# "+roles[role]+"\n\n"+guide).encode(),"official_sources.csv":src,"labels.csv":csvb(head,lines)})
    kits["coordinator_KO.md"]=(f"# 독립 주석 배정\n\n공개 원본 후보 {len(downloads)}문서에서 파일·텍스트 중복 제외 후 {len(members)}문서, {group_n}기관 묶음을 포함합니다. A.zip과 B.zip을 각각 다른 사람에게 전달하고 두 자료를 독립 봉인합니다. C.zip은 조정 담당자에게 제공합니다. 각 보조 ZIP만 전달하세요. 연구 실행 원장에는 모델의 동결 예측이 있어 주석자에게 배포할 수 없습니다. 승인되지 않은 곳으로 파일을 전송하지 않았습니다. 아직 등록된 작업시간 및 채점값은 없습니다.\n").encode()
    dest=ROOT/"device/blind_annotation_kit.zip";dest.write_bytes(zipb(kits))
    summary={"year_frame":frame["rows_2024_distinct"],"previous_excluded":frame["excluded_rows"],"eligible":len(downloads),"initially_eligible_groups":len({r["group"] for r in downloads}),"downloaded":sum(r["status"]=="downloaded" for r in downloads),
             "status":dict(blocks),"blind_docs":len(members),"blind_groups":group_n,"old_linked":len(exposure["old_linked_documents"]),"within_component_duplicates":len(exposure["within_component_duplicates"]),"transitive_extra_exclusions":len(exposure["initial_predicted_removed_transitively"]),"predicted":len(ready),"predicted_groups":len({r["group"] for r in ready}),"kit_sha256":sha(dest.read_bytes()),"external_labels":0,"independent_raters":0,"adjudications":0,"quality_scores":None,"reader":receipt}
    with zipfile.ZipFile(ROOT/"device/activation.zip") as z:
        a=json.loads(z.read("input_activation.json"));assert a["prediction_cache_sha256"]==receipt["predictions_sha256"] and a["docs"]==len(ready)
        summary["source_rule_counts"]=a["counts"]
    (ROOT/"results/prospective_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(len(members),group_n,dict(blocks))
if __name__=="__main__":main()
