from pathlib import Path
p=Path(__file__).resolve().parents[1];s=(p.parent/'docflow_followup_exec/deployment/integration_service.py').read_text()
def repl(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
repl('OUT=HERE/"integrated_receipts"','PRIOR=ROOT/"followup_exec_20261122"\nsys.path.append(str(PRIOR))\nOUT=HERE/"integrated_receipts"')
repl('if not (OUT/"policy_freeze.json").exists():subprocess.run([exe,"-u",runner,"init"],check=True)','''if not (OUT/"policy_freeze.json").exists():
        import shutil
        old=PRIOR/"integrated_receipts"
        before=read(old/"policy_freeze.json")
        for c,g in before["gates"].items():
            src=old/(c+".joblib")
            assert h(src)==g["hash"]
            shutil.copyfile(src,OUT/src.name)
        save(OUT/"policy_freeze.json",dict(before,worker_sha=h(Path(__file__)),candidate="shadow rule both fields",selection=h(HERE/"freeze.json")))''')
repl('while not (HERE/"service_receipts"/"9-legacy.json").exists():time.sleep(15)','assert (PRIOR/"integrated_receipts"/"9-enhanced.json").is_file()')
repl('ids=ns["roster"]();random.Random','ids=json.loads((HERE/"freeze.json").read_bytes())["service_roster"];assert set(ids)<=set(ns["roster"]());random.Random')
repl('assert len(read(path)["ids"])==59','assert len(read(path)["ids"])==len(json.loads((HERE/"freeze.json").read_bytes())["service_roster"])')
repl('from serving_policy import with_review_protection\n        after=with_review_protection(d,after,review_ids,arm=="enhanced")','''from serving_policy import with_review_protection
        import live_policy
        original_after=after.copy()
        if arm=="enhanced":
            after,states,elapsed=live_policy.apply(d,after,review_ids,ad="old_rule",probe=True)
        else:
            stamp=time.perf_counter();after=with_review_protection(d,after,review_ids,True);elapsed=time.perf_counter()-stamp;states={}
        assert all(after.get(s)==original_after.get(s) for s in review_ids)
        from fields import box_union
        checks=0
        for key,rec0 in states.items():
            v0=rec0.get("evidence") or rec0.get("value")
            if not v0 or not v0.get("text"):continue
            words=d["pages"][v0["page"]];ix=v0["words"]
            assert ix and " ".join(words[t][0] for t in ix)==v0["text"] and list(box_union([words[t][1] for t in ix]))==v0["box"],(d["id"],key)
            checks+=1
        rec.update(post_seconds=elapsed,action_states=states,source_checks=checks)''')
repl('data["action_tally"]=live','data["action_tally"]=live\n    data["state_parity"]=sum(live[i]["action_states"]==perdoc[i]["action_states"] for i in ids)')
(p/'src/windows_check.py').write_text(s)
