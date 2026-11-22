from freeze import *
import zipfile,shutil
from collections import Counter
from datetime import datetime,timezone
REL=HERE/'release';Z=HERE/'work/device_evidence.zip';PUB=HERE/'work/device'
report=REL/'DocFlow_R_Ad_Amendment_Execution_Results_KO.md';bundle_zip=REL/'DocFlow_R_Ad_Amendment_Execution_Evidence.zip'
def pct(x):return f'{x*100:.2f}'
def ci(v,scale=100):return f"{v['point']*scale:+.2f} [{v['ci'][0]*scale:+.2f}, {v['ci'][1]*scale:+.2f}]"
def servicedata():
    out={}
    for mode in ('linux','windows'):
        arms={}
        for a in ('current','shadow'):
            if mode=='linux':runs=[jread(R/f'post_{j}_{a}.json') for j in range(10)]
            else:
                suf='enhanced' if a=='shadow' else a;runs=[jread(PUB/'integrated_receipts'/f'{b}-{suf}.json') for b in range(10)]
                assert all(x['wire_version']==2 and x['device']=='cuda' for x in runs)
            for j,r in enumerate(runs):
                assert len(r['ids'])==len(set(r['ids']))==14
                assert set(r['ids'])==set(jread(R/'freeze.json')['service_roster'])
            pp=np.array([np.quantile(x['times' if mode=='windows' else 'end_to_end'],.95) for x in runs]);calls=sum(len(x['ids']) for x in runs)
            arms[a]=dict(calls=calls,p95_vector=pp.tolist(),p95=float(pp.mean()),cold=np.mean([x['cold'] for x in runs]),parity=sum(x['parity_count' if mode=='windows' else 'matched'] for x in runs),ids=[x['ids'] for x in runs])
            if mode=='windows':
                kids=[v for r in runs for v in r['action_tally'].values()]
                active=Counter()
                for row in runs:
                    for i,item in row['action_tally'].items():
                        if not item['action_states']:continue
                        source=REGISTRY[i]['corpus'];name='advertisement' if source==AD else REGISTRY[i]['template'];active[name]+=1
                arms[a]['requests_with_action']=dict(active)
                arms[a].update(interrupted=sum(x['device_interrupted'] for x in runs),states_equal=sum(x['state_parity'] for x in runs),state_actions=sum(len(v['action_states']) for v in kids),review_overlap=sum(len(set(v['review_ids'])&set(v['action_states'])) for v in kids),source=sum(v['source_checks'] for v in kids),reviews=sum(len(v['review_ids']) for v in kids),post_ms=1000*np.mean([v['post_seconds'] for v in kids]),warmups=3*len(runs))
        assert arms['current'].pop('ids')==arms['shadow'].pop('ids')
        x,y=[np.array(arms[a]['p95_vector']) for a in ('current','shadow')];idx=np.random.default_rng(20261122).integers(0,10,(10000,10));draw=y[idx].mean(1)/x[idx].mean(1)
        out[mode]=dict(arms=arms,ratio=float(y.mean()/x.mean()),ci95=np.quantile(draw,[.025,.975]).tolist())
    return out
def build():
    REL.mkdir(exist_ok=True);PUB.mkdir(exist_ok=True)
    with zipfile.ZipFile(Z) as z:
        assert z.testzip() is None;z.extractall(PUB)
    sr=servicedata();save(R/'service_summary.json',sr)
    fe=jread(R/'freeze.json');aa=jread(R/'analysis.json');po=jread(R/'power.json');ss=jread(R/'sensitivity.json')
    blind=jread(PUB/'public/blind_summary.json');frame=jread(PUB/'public/frame_receipt.json')
    for f,k in [('annotation_queue.json','queue_sha'),('sealed_predictions.json','predictions_sha')]:assert shafile(PUB/'public'/f)==blind[k]
    identifiers={r['id'] for r in jread(PUB/'public/annotation_queue.json')}
    assert len(identifiers)==blind['new_evaluated']==len({r['id'] for r in jread(PUB/'public/sealed_predictions.json')})
    for n,h in fe['sha256'].items():assert shafile(HERE.parent/n)==h
    for n,h in jread(R/'prediction_freeze.json')['sha256'].items():assert shafile(R/n)==h
    assert fe['ad_deployment']=='C11' and set(fe['names'].values())=={'current'}
    assert aa['archive']['bad']==0
    assert aa['archive']['cached_reg_mismatches']==0
    qdir=HERE/'work/annotation';qdir.mkdir(exist_ok=True);q=jread(PUB/'public/annotation_queue.json')
    for role in ('reader_a','reader_b','adjudication'):
        save(qdir/(role+'_template.json'),dict(annotator='',queue_sha=blind['queue_sha'],blinded_to_predictions=None,independent_first_pass=None,documents=[dict(id=r['id'],fields={k:dict(status='',text='',page=None,box=None) for k in N.ROLES}) for r in q]))
    ab=aa['ad_dev'];a=ab['C11'];selected=ab['selected'];e=selected['effect'];vals=aa['reg_archived']['Amendment'];rr=aa['reg_dev'];g=aa['rows'];field=N.ROLES[0];client=N.ROLES[1]
    hist=aa['ad_archived'];w=sr['windows'];lin=sr['linux'];w0=w['arms']['current'];w1=w['arms']['shadow']
    lines=['# DocFlow-R 광고 설명·Amendment 이름 개선 실험 결과',
    '', '## 적용 결정','',
    '운영에는 현재 광고 C11 정책과 기존 이름 추출기를 유지한다. 보호 규칙은 광고 표의 완전 행을 회복했다. Amendment 주체명은 약한 CPU 입력에서 크게 개선됐지만 기존 신경망 입력에서의 추가 효과와 검토 부담이 채택 기준을 충족하지 못했다. 의뢰인명 후보는 실제 양성을 복원하지 못했다. 새 가중치 학습은 CPU에서만 진행했다. Windows GPU는 동결 가중치의 서비스 추론에만 사용했다.','',
    f"48개 신규 기관의 원문과 미채점 예측을 고정했다. 독립 주석과 제3자 조정이 완료된 문서는 {blind['independent_gold']}건이다. 아래 수치는 개발 교차검증 또는 이미 노출된 문서의 회귀 비교다.",'',
    '## 1. 광고 설명을 복원한 행과 잃은 행','',
    f"광고 80문서·38개 양식 묶음의 4폴드 중첩 검증에서 모든 바깥 폴드가 원래 설명을 보호하는 단순 규칙을 선택했다. 전체 정답은 {a['rows']:,}행이다. 완전 행은 {int(a['perfect'])}개({pct(a['perfect']/a['rows'])}%)에서 {int(selected['perfect'])}개({pct(selected['perfect']/a['rows'])}%)로 늘었다. C11에 비해 새로 맞힌 행은 {g['gain']}개, 잃은 행은 {g['lost']}개다. 보호 기준에서 이미 맞은 208행은 모두 유지했다.",'',
    '| 개발 비교군 | 완전 행 | 평균 문서 가중 손실 |','|---|---:|---:|']
    for k,lab in [('C11','기존 C11'),('amount','금액만 변경'),('protect','행에 연결한 원래 설명 보호'),('old_rule','기존값·현재값 중 단순 규칙'),('threshold_0.35','설명 문턱 0.35'),('threshold_0.5','설명 문턱 0.50'),('threshold_0.65','설명 문턱 0.65'),('expanded_rule','경계 확장 + 단순 규칙'),('learn_1_1_0','경계 확장 + 학습 점수'),('no_delete_guard','삭제 근거 검사 제거'),('no_harm_penalty','기존 정답 훼손 벌점 제거')]:lines.append(f"| {lab} | {int(ab[k]['perfect'])} | {ab[k]['avg_loss']:.4f} |")
    lines+=['',f"완전 행 비율 차이는 {ci(e['rows'])}%p였다. 손실 차이는 {ci(e['loss'],100)}점이다(손실 ×100). 사전 기준은 완전 행 구간 하한 +2%p 초과와 손실 구간 상한 +1점 미만이다. 두 조건 모두 개발에서 충족하지 못했다. 최대 기여 양식을 제외하면 완전 행 차이는 {ci(g['drop_top']['rows'])}%p, 양식 동일가중 평균은 {pct(g['group_equal_gain'])}%p다. 최소비용 동률 처리로 완전 행 수가 달라질 수 있는 문서는 {g['tied_docs']}건이었다.",'',
    f"정답 설명 1,152개 중 행·후보 일대일 대응에서 값이 도달 가능한 개수는 {aa['candidate_reach']['original'][0]}개에서 {aa['candidate_reach']['expanded'][0]}개로 늘었다. 같은 페이지·상자 IoU 0.30까지 요구하면 {aa['candidate_reach']['original'][1]}개에서 {aa['candidate_reach']['expanded'][1]}개다. 후보 확장이 실제 선택 정확도로 곧장 이어지지 않았다. 삭제 근거를 제거하면 맞은 행이 97개로 떨어졌다. 이 실험의 가장 재현성 있는 기여는 원문 후보를 늘리는 모델보다 기존 행과 이미 읽은 설명을 다시 연결하고 함부로 삭제하지 않는 처리다.",'',
    '## 2. 동결 가중치 및 과거 광고 문서에서의 재생','',
    '| 자료 | 문서 | 완전 행 비율 차이, %p [98.75% 구간] | 평균 손실 차이 ×100 [98.75% 구간] |','|---|---:|---:|---:|']
    for k,lab in [('dev','신경망 개발'),('refresh','신경망 갱신'),('final','과거 신경망 전체'),('final/known','기존 양식 부분집합'),('final/utl','엄격한 새 양식 부분집합'),('fresh','과거 CPU 추가 자료'),('fresh/low_overlap','CPU 저유사도 부분집합')]:
        v=hist[k]['probe'];ef=ss['fresh_grouping']['all' if k=='fresh' else 'low_overlap'] if k.startswith('fresh') else v['effect']
        t=ci(ef['rows']) if ef['rows']['groups']>1 else f"{ef['rows']['point']*100:+.2f} [산출 유보]";u=ci(ef['loss']) if ef['loss']['groups']>1 else f"{ef['loss']['point']*100:+.2f} [산출 유보]"
        lines.append(f"| {lab} | {v['docs']} | {t} | {u} |")
    lines+=['','신경망은 시드 17·41·73을 문서 안에서 먼저 평균했다. 94건·30건은 255건의 부분집합이다. CPU 추가 자료의 양식 식별은 추정값이다. 문서별 중복 ID와 추정 양식을 연결하고 라우터 미분류를 한 묶음으로 합친 민감도 구간을 표에 사용했다. 전체 141건이 17묶음, 저유사도 19건이 1묶음이어서 두 표본의 확증 판정을 유보한다. 255건에서는 행 개선의 구간 하한이 +2%p에 미달했다. 다시 튜닝한 적 없는 새로운 표본에서의 효용으로 해석할 수 없다.','',
    '## 3. Amendment에서 역할별로 달라진 결과','',
    '| 입력·역할 | 비교 | TP / FP / FN | F1 | 검토 요청 |','|---|---|---:|---:|---:|']
    for nm,st,arms in [('기관 분리 개발 50건',rr,[('current','동결 신경망 OOF 입력'),('old_aux','이전 보조 추출기'),('nearest','표제와 가장 가까운 한 줄'),('rule111','경계·역할 근거 규칙'),('learn_0.5_0','학습 선택기'),('selected','안쪽 폴드 선택 정책')]),('과거 CPU 231건',vals,[('current','동결 서비스 후처리'),('probe','경계·역할 근거 규칙')])]:
        for k,lab in [(field,'등록 주체'),(client,'외국 의뢰인')]:
            for arm,method in arms:
                v=st[k][arm];f1=f"{v['f1']:.3f}" if v['positive'] else '양성 0건'
                lines.append(f"| {nm} · {lab} | {method} | {v['tp']} / {v['fp']} / {v['fn']} | {f1} | {v['reviews']} |")
    lines+=['',f"개발 주체명 F1 차이는 단순 규칙이 {ci(aa['reg_development_ci']['rule111']['f1'])}%p, 안쪽 폴드 선택 정책은 {ci(aa['reg_development_ci']['selected']['f1'])}%p였다. 단순 최근접 한 줄이 전체 규칙과 같은 TP·FP·FN을 얻었다. 주체명 경계 확장이나 학습 순위기의 독자적 이득은 확인되지 않았다. 원본 Amendment 50건 중 제목 라우터가 인식한 것은 40건, 나머지 10건은 기존 경로를 사용했다. 후보에서 주체명 정답을 찾은 34건은 라우팅된 새 후보 경로의 수치다. 전체 F1에는 기존 경로가 맞힌 값도 포함한다.",'',
    f"과거 CPU 231건에서는 주체명 F1 차이가 {ci(aa['reg_historical_ci']['f1'])}%p였다. 의뢰인명이 실제로 없는 223건에서는 이름 오출력이 222건에서 37건으로 줄었다. 차이는 {ci(aa['reg_historical_ci']['false_on_absent'])}%p다. 동시에 실제 의뢰인명 8건의 재현은 두 방법 모두 0건이었고, 새 규칙은 의뢰인명 185건과 등록 주체명 10건을 검토로 보냈다. 100문서당 약 84건의 필드 검토 요청으로, 허용한 5건을 초과한다. 개발 신경망 경로에서 의뢰인명 오출력은 두 방법 모두 1/50이었다. 약한 CPU 기본값에서 확인한 오출력 감소를 기존 신경망과의 차이로 옮겨 주장할 수 없다.",'',
    '## 4. 원자료와 서비스 운영 검증','',
    f"신경망·CPU 개발·과거 재생을 합쳐 {aa['archive']['records']:,}개 문서·시드 기록을 새로 만들었다. 광고 비설명 필드와 과거 대조군 점수를 대조했고, 검증한 변경 원문 근거 {aa['archive']['source_checks']:,}건의 문자열·페이지 내 단어·좌표 불일치는 {aa['archive']['bad']}건이었다. 등록 대조군의 필드별 캐시 불일치는 {aa['archive']['cached_reg_mismatches']}건이었다. 실제 점수는 예측 원장 4개를 먼저 저장하고 해시로 고정한 뒤 계산했다. 비대상 과거 Short Form 361건과 Dissemination Report 273건에서 출력이 바뀐 문서는 모두 0건이었다.",'',
    f"JwB Windows에서 광고 6건, Amendment 6건, 기타 등록 2건을 같은 시드·가중치·문서 순서·동시성 1로 서비스했다. 서로 다른 새 프로세스에서 각 첫 요청 및 워밍업 3회를 분리하고 10개 대응 블록의 선행 순서를 5회씩 바꿨다. 후보는 두 개선을 모두 켠 실험용 API이며 현재 운영 선택은 기존값이다. 원래 영역 재읽기·사람 검토 시뮬레이션을 두 경로에 똑같이 적용했다. 새 응답은 조치 상태와 원문 근거를 HTTP 응답에 포함한다. GPU 학습은 실행하지 않았다.",'',
    '| 서비스 측정 대상 | 요청별 오프라인/API 일치 | 기존 / 후보 블록 p95 평균 | 후보/기존 비율 [95% 구간] |','|---|---:|---:|---:|',
    f"| Windows 전체 요청 | {w0['parity']+w1['parity']}/280 | {w0['p95']:.3f} / {w1['p95']:.3f}초 | {w['ratio']:.3f} [{w['ci95'][0]:.3f}, {w['ci95'][1]:.3f}] |",
    f"| Linux 캐시 입력·CPU 후처리 HTTP | {lin['arms']['current']['parity']+lin['arms']['shadow']['parity']}/280 | {1000*lin['arms']['current']['p95']:.1f} / {1000*lin['arms']['shadow']['p95']:.1f} ms | {lin['ratio']:.3f} [{lin['ci95'][0]:.3f}, {lin['ci95'][1]:.3f}] |",'',
    f"Windows 후처리 평균은 {w0['post_ms']:.1f} / {w1['post_ms']:.1f} ms였고, 상태 조치 {w1['state_actions']}건 중 검토 보호 슬롯과 겹친 것은 {w1['review_overlap']}건이었다. 후보 원문 재구성 검사 {w1['source']}건, 후보 상태 별도 대조 {w1['states_equal']}/140건이다. 중간 장치 대기로 표시된 블록 실행은 두 경로 합계 {w0['interrupted']+w1['interrupted']}개였다. 지연 허용 상한 1.10은 {'통과했다' if w['ci95'][1]<=1.10 else '통과하지 못했다'}. 상태를 응답에 포함하기 전 초기 계측은 별도로 보존하고 10쌍에서 제외했다. CPU 후처리 단독 경로와 GPU를 포함한 전체 지연은 부하 구성과 단위가 다르다. 이 수치로 운영 피크 트래픽을 추정할 수 없다.",'',
    '## 5. 독립 자료 확보와 남은 판정','',
    f"2024년 FARA Amendment 공식 목록 {frame['fara_rows']}건에서 기존 등록번호·기관 별칭과 기존 후보 기관을 제외하니 {frame['eligible']}건·{frame['groups']}기관이 남았다. 사전에 고정한 해시 순서로 기관당 1건씩 첫 48건을 확보했다. 원본 PDF를 대조하고, OCR을 기존 {blind['previous_ocr']:,}문서 및 신규 문서 사이에서 단어 2·3그램 코사인 0.975와 길이비 0.92로 검사했다. 최종 {blind['new_evaluated']}건의 예측을 정답 없이 봉인했다. 2024년 Short Form 587건은 기존 OCR 해시와 출력이 {blind['short_cached']}건 일치했고 새 경로에서 변경 {blind['short_changes']}건이었다. 이 587건에는 Amendment 독립 주석이 없다.",'',
    '2024년 광고 주문서 공식 조회는 HTTP 403을 반환했다. KRCW·KJUD의 색인에는 주문서 제목이 나타났지만 원문을 검증할 수 없었다. 적격 새 광고 양식은 0건이다. 확인 범위는 이 수집 경로에 한정한다. [FCC 조회](https://www.fcc.gov/search/api) · [KRCW 색인](https://fcc.report/Public-Files/tv/10192?page=2) · [KJUD 색인](https://fcc.report/Public-Files/tv/13814?page=3) · [FARA 원목록](https://efile.fara.gov/bulk/zip/FARA_All_RegistrantDocs.csv.zip)','',
    '두 독립 주석자와 조정자의 정답은 제공되지 않았다. 신규 자료의 F1, 오출력률, 실제 검토 시간·비용은 미측정이다. 공개 명부의 기관명과 메타데이터는 노출 제외에만 사용했으며 정답으로 채점하지 않았다. ZIP의 annotation 폴더에는 정책 출력을 제외한 대상 명단과 주석 양식이 있다. 주석자에게는 이 폴더만 제공한다. 전체 ZIP에는 봉인 예측도 들어 있다. 두 주석자는 서로의 답과 예측을 보지 않고 값·페이지·원문 상자 또는 명시적 부재·확인된 빈칸·판독 불가를 기록한다. 불일치 필드만 제3자가 조정한다.','',
    '광고 개발 자료를 양식 단위로 재표집한 4,000회 표본 설계에서 완전 행 +5%p·손실 차이 0의 대립값을 두었다. 검토한 격자에서 두 기준을 동시에 통과한 비율은 1,500묶음 75.1%, 2,500묶음 95.0%였다. 기관의 실제 의뢰인명 출현율이 3.5%라고 가정하면 양성 30건 이상을 모을 확률 80%에는 약 983문서가 필요하다. 이는 과거 8/231을 참고한 계획 시나리오다. 개발 신경망의 기존 부재 오출력률 2%에서는 설계 대립값인 10%p 절대 감소가 산술적으로 불가능하다. 신규 48건은 주석 자료를 만들기 위한 첫 묶음이며, 성능 확증을 위한 검정력 충족을 뜻하지 않는다.','',
    '## 6. 재현·감사','',
    '점수 구간은 문서 내 시드를 먼저 평균하고 양식 또는 기관의 대응 묶음을 20,000회 재표집해 0.625·99.375 백분위를 사용했다. F1·부재 오출력률·완전 행 비율은 각 반복의 합산 분자로 다시 계산했다. 서비스 구간은 별도로 10,000회 대응 블록 재표집을 사용했다. 평가에 사용한 이름 필드의 원래 철자 foreign_principle_name을 그대로 보존했다. 행 매칭 동률·양식 쏠림, 대조군별 TP·FP·FN, 4개 제거 실험과 추가 요인 비교는 원장에 포함했다. Windows 추론의 라벨 접근은 기존 개발 검토 시뮬레이션이고 신규 48건의 정답 접근은 0회다.','',
    'ZIP의 results/freeze.json이 선택 당시 소스와 입력 해시, results/prediction_freeze.json이 과거 평가 전 예측 해시, MANIFEST.json이 이번 패키지 파일 해시를 담는다. CPU 평가와 장치 측정의 요청 기록을 분리했다. 일부 고정 창에서의 축약과 C11 후보 전체 비교는 선택 이후 개발 민감도 평가로 보완했다. 행별 후보 상한 적용 전후의 원문 단어 인덱스·후보 수·도달률은 candidate_cap_audit 원장에 담았다. 실제 사람 검토 소요 시간은 측정하지 않았다. 개발에서 고른 정책을 되돌려 학습하거나 기준을 느슨하게 조정하지 않았다.','',
    '[승인한 개선 설계](docs/results-ko.md) · [기존 실행 코드·고정 입력 근거](docs/results-ko.md)']
    active=w1['requests_with_action']
    lines+=['',f"Windows 후보 요청 중 광고 {active.get('advertisement',0)}/60건, Amendment {active.get('Amendment',0)}/60건에서 필드별 조치를 반환했다. 비대상 등록 요청에서 조치를 반환한 건수는 {sum(n for k,n in active.items() if k not in ('advertisement','Amendment'))}/20건이다. 같은 문서가 블록마다 한 번씩 포함된다."]
    aux=jread(R/'extra_audits.json');lim=aux['candidate_cap'];before=aux['oracle']['before'];after=aux['oracle']['after']
    lines+=['','## 부록. 후보 상한 및 이전 실험과의 연결','',f"광고 개발 후보 생성 시도 {lim['attempts']:,}회에서 동일 행·페이지·단어 인덱스를 합친 뒤 {lim['unique']:,}개가 남았다. 행당 추가 후보 최대 24개를 적용해 {lim['dropped']:,}개를 제외했다. 상한 전후 설명의 값 도달은 {before[0]} → {after[0]}, 값·위치 도달은 {before[1]} → {after[1]}이었다. 개발 등록 주체명의 후보 도달 {aa['reg_reach'][field]}건 중 최종 출력이 정답인 문서는 {aux['rank_reachable'][field]}건이었다. 임의의 추출기 점수 대신 후보 구성과 실제 선택을 분리해 확인한 수치다.",'']
    cache=jread(R/'local_verification.json')['cache_payload_comparisons']
    fixtures=jread(R/'interface_fixtures.json')['tests']
    assert all(r['passed'] for r in fixtures)
    lines.append(f"과거 광고 대조군의 전체 출력 객체 {cache['ad_full_control_compared']}건과 과거 Short Form 의뢰인명 {cache['short_foreign_compared']}건이 기존 보관본과 각각 전부 같았다. 값·명시적 부재·빈칸·첨부 참조의 합성 인터페이스 검사 4개도 모두 설계 상태를 반환했다. 이 네 건은 이름 정확도나 독립 평가 분모에서 제외했다.")
    lines.append('')
    with zipfile.ZipFile(PRE/'device/ancillary.zip') as old_zip:
        live=json.loads(old_zip.read('r3_live_audit.json'))
    frozenzip=OLD/'input/DocFlow_R_Final_Execution_Evidence.zip';primary=live['worker']['delivery']
    assert shafile(frozenzip)==primary['zip_sha256'] and primary['verified_core_fits']==36
    save(R/'prior_R3_receipt.json',live)
    lines.append(f"이전 DF-00~DF-08 원래 실험의 완료 감사에는 본 적합 {primary['verified_core_fits']}개와 최종 채점 JSON 두 개가 기록되어 있다. 이번에 읽은 이전 최종 ZIP SHA-256은 {primary['zip_sha256']}로 이전 Windows 영수증과 같았다. 이번 CPU 후보 학습, CPU/GPU 별도 시간 계측, 신규 자료 확보는 이 36개에 추가하지 않았다.")
    report.write_text('\n'.join(lines)+'\n',encoding='utf8')
    save(R/'dependencies.json',{str(p.relative_to(HERE.parent)):shafile(p) for p in [OLD/'input/DocFlow_R_Final_Execution_Evidence.zip',OLD/'evidence/parameters.json',PRE/'results/neural_transfer.jsonl.gz',PRE/'results/archived_scores.jsonl.gz',PRE/'deployment/serving_parameters.json']})
    files={f'src/{p.name}':p for p in (HERE/'src').glob('*.py')}
    files.update({f'results/{p.name}':p for p in R.iterdir() if p.is_file()})
    files.update({f'annotation/{p.name}':p for p in qdir.glob('*.json')})
    files['annotation/annotation_queue.json']=PUB/'public/annotation_queue.json'
    files['windows/device_evidence.zip']=Z
    files['design/approved_design_KO.md']=next((HERE.parent/'docflow_application_design').glob('*.md'))
    files['design/development_folds.csv']=PRE/'design/development_folds.csv';files[report.name]=report
    files['REPRODUCE.md']=HERE/'work/REPRODUCE.md'
    manifest={k:dict(bytes=p.stat().st_size,sha256=shafile(p)) for k,p in files.items()}
    with zipfile.ZipFile(bundle_zip,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for k,p in sorted(files.items()):z.write(p,k)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(bundle_zip) as z:
        assert not z.testzip() and all(hashlib.sha256(z.read(k)).hexdigest()==v['sha256'] for k,v in manifest.items())
    print(json.dumps({p.name:[p.stat().st_size,shafile(p)] for p in [report,bundle_zip]}))
if __name__=='__main__':build()
