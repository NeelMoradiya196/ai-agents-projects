
import json
import random
import re
from collections import defaultdict, Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEG = ROOT / "segments_v2.jsonl"
EVID = OUT / "step2_layer3_authoritative_segment_evidence.csv"
OCR = OUT / "dataset_b_ocr_translated_20pct.jsonl"

SEM_OUT = OUT / "step2_layer6_semantic_segment_profiles.csv"
VAL_OUT = OUT / "step2_layer6_propagation_holdout_validation.csv"
FAM_OUT = OUT / "step2_layer6_semantic_family_summary.csv"

FAMILIES = ["pi","la","ob","si","rt"]
SEED = 20260913
HOLDOUT_N = 40

BUSINESS_TERMS = {
    "pi":["expense reimbursement","expense settlement","payroll change","transportation expense","dependent deduction","payroll","salary","deduction"],
    "la":["attendance","timekeeping","leave","vacation","paid leave","flexible working hours","overtime","holiday"],
    "ob":["new hire","onboarding","joining","new-hire reconciliation","joining date","employment category","department","my number","employment insurance","health insurance","commuting allowance","family allowance","reconciliation"],
    "si":["social insurance","maternity leave","childcare leave","caregiver leave","exemption","social insurance premiums"],
    "rt":["resident tax","tax payment","special collection","tax"],
}
ACTIONS = {
    "approve":["approve","approval"],
    "hold":["hold"],
    "return_for_correction":["return for correction","reject back"],
    "reconciliation_complete":["reconciliation complete"],
    "processing_complete":["processing complete"],
    "unconfirmed":["unconfirmed"],
    "awaiting_processing":["awaiting processing"],
    "unprocessed":["unprocessed"],
    "confirm_registration":["confirm registration"],
}
FIELDS = [
    "employee id","full name","name","amount","status","processing comment","category","type",
    "start date","end date","department","joining date","employment category","my number",
    "employment insurance","health insurance","commuting allowance","family allowance",
    "social insurance","resident tax","paid leave","attendance"
]

def norm(x):
    return re.sub(r"\s+"," ",str(x or "")).strip()

def load_segments():
    rows=[]
    with SEG.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df=pd.DataFrame(rows)
    if len(df)!=540:
        raise RuntimeError(f"Expected 540 segments, got {len(df)}")
    df["segment_index"]=df.groupby("session_id").cumcount()+1
    df["segment_key"]=df["session_id"].astype(str)+"::"+df["segment_index"].astype(str)
    return df

def load_ocr():
    rows=[]
    with OCR.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            o=json.loads(line)
            sid=str(o.get("session_id","")); idx=o.get("segment_index")
            if not sid or idx is None: continue
            rows.append({
                "segment_key":f"{sid}::{int(idx)}",
                "ocr_text":norm(o.get("english_translation","")),
                "ocr_mean_score":float(o["ocr_mean_score"]) if o.get("ocr_mean_score") not in (None,"") else None,
                "ocr_records":1
            })
    return pd.DataFrame(rows).groupby("segment_key").agg(
        ocr_text=("ocr_text",lambda s:"\n".join(s.astype(str))),
        ocr_mean_score=("ocr_mean_score","mean"),
        ocr_records=("ocr_records","sum"),
    ).reset_index()

def load_evidence():
    d=pd.read_csv(EVID,keep_default_na=False)
    d["segment_key"]=d["session_id"].astype(str)+"::"+d["segment_index"].astype(str)
    return d

def routes(v):
    out=[]
    for x in str(v or "").split("|"):
        m=re.search(r"/#(/[^/?#\s]+)",x)
        if m: out.append(m.group(1).lower())
    return sorted(set(out))

def docs(apps, windows):
    t=(str(apps or "")+" | "+str(windows or "")).lower()
    d=[]
    if "word" in t or "winword" in t or ".doc" in t: d.append("Word/document")
    if "notepad" in t or ".txt" in t: d.append("Notepad/text")
    if "excel" in t or ".xls" in t: d.append("Excel/spreadsheet")
    return sorted(set(d))

def variant(apps):
    t=str(apps or "").lower()
    if "word" in t: return "word_assisted"
    if "notepad" in t: return "notepad_assisted"
    if "excel" in t: return "excel_assisted"
    return "browser_only"

def build_profiles():
    seg=load_segments()
    ev=load_evidence()
    ocr=load_ocr()
    d=seg.merge(ev,on=["segment_key","session_id","segment_index","label"],how="left",validate="one_to_one")
    d=d.merge(ocr,on="segment_key",how="left",validate="one_to_one")
    d["ocr_text"]=d["ocr_text"].fillna("").map(norm)
    d["ocr_records"]=d["ocr_records"].fillna(0).astype(int)
    d["ocr_direct"]=d["ocr_records"].gt(0)
    rows=[]
    for _,r in d.iterrows():
        fam=str(r["label"])
        text=r["ocr_text"].lower()
        terms=[t for t in BUSINESS_TERMS.get(fam,[]) if t in text]
        acts=[k for k,ps in ACTIONS.items() if any(p in text for p in ps)]
        fs=[f for f in FIELDS if f in text]
        rs=routes(r.get("urls",""))
        ds=docs(r.get("apps",""),r.get("windows",""))
        rows.append({
            "segment_key":r["segment_key"],"session_id":r["session_id"],"segment_index":int(r["segment_index"]),
            "family":fam,"duration_seconds":r.get("duration_seconds"),"event_count":r.get("event_count"),
            "application_variant":variant(r.get("apps","")),"routes":" | ".join(rs),"documents":" | ".join(ds),
            "business_terms":" | ".join(sorted(set(terms))),"fields":" | ".join(fs),
            "actions_status":" | ".join(acts),"japanese_ocr":r.get("japanese_ocr","[]"),
            "english_translation":r["ocr_text"],"ocr_screenshot_count":int(r["ocr_records"]),
            "ocr_mean_confidence":r.get("ocr_mean_score",0),"ocr_status":"ocr_direct" if r["ocr_direct"] else "no_ocr"
        })
    return pd.DataFrame(rows)

def sig(row):
    return {
        "routes":frozenset(x.strip() for x in str(row["routes"]).split("|") if x.strip()),
        "fields":frozenset(x.strip() for x in str(row["fields"]).split("|") if x.strip()),
        "documents":frozenset(x.strip() for x in str(row["documents"]).split("|") if x.strip()),
        "variant":str(row["application_variant"])
    }

def jac(a,b):
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return len(a&b)/len(a|b)

def score(a,b):
    s=0.40*jac(a["routes"],b["routes"])+0.40*jac(a["fields"],b["fields"])+0.15*jac(a["documents"],b["documents"])+0.05*(a["variant"]==b["variant"])
    if a["routes"] and b["routes"] and a["routes"]==b["routes"]: s+=0.15
    return s

def make_refs(train):
    refs=[]
    for fam in FAMILIES:
        g=train[(train.family==fam)&(train.ocr_status=="ocr_direct")].copy()
        groups=defaultdict(list)
        for _,r in g.iterrows():
            terms=tuple(x.strip() for x in str(r["business_terms"]).split("|") if x.strip())
            rs=tuple(x.strip() for x in str(r["routes"]).split("|") if x.strip())
            if terms:
                groups[(terms,rs)].append(r)
        for (terms,rs), rows in groups.items():
            if len(rows)<2: continue
            gd=pd.DataFrame(rows)
            refs.append({
                "key":f"{fam}::{'+'.join(terms)}::{'|'.join(rs)}",
                "family":fam,"terms":frozenset(terms),"routes":frozenset(rs),
                "fields":frozenset(x.strip() for v in gd["fields"] for x in str(v).split("|") if x.strip()),
                "documents":frozenset(x.strip() for v in gd["documents"] for x in str(v).split("|") if x.strip()),
                "variant":Counter(gd["application_variant"]).most_common(1)[0][0],
                "sources":list(gd["segment_key"])
            })
    return refs

def predict(row,refs):
    c=[r for r in refs if r["family"]==row["family"]]
    if not c: return ("",0,"unresolved_no_reference","")
    a=sig(row); scored=sorted([(score(a,sig(pd.Series({
        "routes":" | ".join(r["routes"]),"fields":" | ".join(r["fields"]),
        "documents":" | ".join(r["documents"]),"application_variant":r["variant"]
    })) ),r) for r in c], key=lambda x:x[0], reverse=True)
    best_s,best=scored[0]; second=scored[1][0] if len(scored)>1 else -1
    margin=best_s-second
    if best_s<0.55: status="unresolved_low_score"
    elif margin<0.08: status="unresolved_tie"
    else: status="propagated_high_confidence"
    return best["key"],best_s,status," | ".join(sorted(best["sources"][:10]))

def holdout(df):
    eligible=df[(df.ocr_status=="ocr_direct")&df.family.isin(FAMILIES)].copy()
    rng=random.Random(SEED)
    selected=[]
    base=HOLDOUT_N//len(FAMILIES)
    for fam in FAMILIES:
        idx=list(eligible[eligible.family==fam].index); rng.shuffle(idx); selected+=idx[:base]
    rest=[i for i in eligible.index if i not in selected]; rng.shuffle(rest); selected+=rest[:HOLDOUT_N-len(selected)]
    ho=eligible.loc[selected].copy(); tr=df.drop(selected).copy(); refs=make_refs(tr)
    out=[]
    for _,r in ho.iterrows():
        key,s,status,sources=predict(r,refs)
        true=set(x.strip() for x in str(r["business_terms"]).split("|") if x.strip())
        pred_key_terms=set()
        if key:
            parts=key.split("::")
            if len(parts)>1: pred_key_terms=set(parts[1].split("+"))
        route_true=set(x.strip() for x in str(r["routes"]).split("|") if x.strip())
        route_pred=set()
        if key and "::" in key and key.split("::")[-1]:
            route_pred=set(key.split("::")[-1].split("|"))
        semantic=bool(true and pred_key_terms and true & pred_key_terms)
        route_ok=(not route_true) or (route_true==route_pred)
        correct=(status=="propagated_high_confidence" and semantic and route_ok)
        out.append({"segment_key":r["segment_key"],"family":r["family"],"match_score":round(s,4),
                    "status":status,"semantic_match":int(semantic),"route_match":int(route_ok),"correct":int(correct),
                    "predicted_workflow":key,"reference_source_segments":sources})
    return pd.DataFrame(out)

def main():
    print("="*80); print("STEP 2 — LAYER 6 SEMANTIC AGGREGATION + PROPAGATION VALIDATION"); print("="*80)
    df=build_profiles()
    val=holdout(df)
    # Derive the direct-OCR flag explicitly before family aggregation.
    df["ocr_direct"] = (
        pd.to_numeric(
            df["ocr_screenshot_count"],
            errors="coerce",
        )
        .fillna(0)
        .gt(0)
        .astype(int)
    )

    fam = (
        df.groupby("family")
        .agg(
            segments=("segment_key", "size"),
            ocr_direct=("ocr_direct", "sum"),
            ocr_screenshots=("ocr_screenshot_count", "sum"),
        )
        .reset_index()
    )

    fam["ocr_coverage_pct"] = (
        fam["ocr_direct"]
        / fam["segments"]
        * 100
    )
    if not val.empty:
        v=val[val.status=="propagated_high_confidence"]
        print("\nHOLDOUT RESULTS")
        print(val.groupby(["family","status"]).agg(cases=("correct","size"),correct=("correct","sum"),mean_score=("match_score","mean")).reset_index().to_string(index=False))
        print(f"\nHoldout cases: {len(val)}")
        print(f"Accepted high-confidence: {len(v)}")
        print(f"Correct accepted: {int(v.correct.sum())}")
        print(f"Accepted precision: {v.correct.mean()*100:.1f}%" if len(v) else "Accepted precision: N/A")
        print("\nPer-family accepted precision:")
        for famn,g in val.groupby("family"):
            a=g[g.status=="propagated_high_confidence"]
            print(f"  {famn}: {a.correct.mean()*100:.1f}% ({int(a.correct.sum())}/{len(a)})" if len(a) else f"  {famn}: N/A")
    df.to_csv(SEM_OUT,index=False,encoding="utf-8-sig")
    val.to_csv(VAL_OUT,index=False,encoding="utf-8-sig")
    fam.to_csv(FAM_OUT,index=False,encoding="utf-8-sig")
    print("\nFAMILY COVERAGE"); print(fam.to_string(index=False))
    print("\nOutputs:"); print(SEM_OUT); print(VAL_OUT); print(FAM_OUT)
    print("\nLayer 6 semantic aggregation + propagation validation complete. segments_v2.jsonl unchanged.")

if __name__=="__main__":
    main()
