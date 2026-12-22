"""Generate confusion matrices, per-class metrics, demographic slices and latency."""
from pathlib import Path
import json, time
import joblib, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from .config import RAW_DIR, MODEL_DIR, REPORT_DIR, AGE_MAX
from .data_loader import read_split, load_metadata
from .risk import risk_label
from .preprocessing import FeatureTransformer

def main():
    out=REPORT_DIR/"figures"; tables=REPORT_DIR/"tables"
    out.mkdir(parents=True,exist_ok=True); tables.mkdir(parents=True,exist_ok=True)
    test=read_split(RAW_DIR,"test")
    test["AGE"]=pd.to_numeric(test["AGE"],errors="coerce")
    test=test[test.AGE<=AGE_MAX].copy()
    for path in MODEL_DIR.glob("*.joblib"):
        bundle=joblib.load(path)
        # Stored transformer was fit on train+validation. Transform directly.
        X=bundle["transformer"].transform(test)
        y=test.PATHOLOGY.astype(str).to_numpy()
        model=bundle["model"]; pred=model.predict(X)
        labels=sorted(set(y)|set(pred))
        cm=confusion_matrix(y,pred,labels=labels)
        fig,ax=plt.subplots(figsize=(14,12))
        ConfusionMatrixDisplay(cm,display_labels=labels).plot(
            ax=ax,xticks_rotation=90,cmap="Blues",colorbar=False)
        fig.tight_layout(); fig.savefig(out/f"confusion_{path.stem}.png",dpi=160); plt.close(fig)
        pd.DataFrame(classification_report(y,pred,output_dict=True,zero_division=0)).T.to_csv(
            tables/f"classification_report_{path.stem}.csv")
        subgroup=test.copy(); subgroup["prediction"]=pred
        subgroup["age_group"]=pd.cut(subgroup.AGE,[-1,2,5,9,12],
            labels=["0-2","3-5","6-9","10-12"])
        from .metrics import evaluate
        rows=[]
        for col in ["SEX","age_group"]:
            for group,part in subgroup.groupby(col,observed=False):
                if len(part)==0: continue
                m=evaluate(part.PATHOLOGY.astype(str),part.prediction)
                rows.append({"attribute":col,"group":str(group),"n":len(part),**m})
        pd.DataFrame(rows).to_csv(tables/f"bias_{path.stem}.csv",index=False)
        # Warm-up then per-row timing, CPU inference only.
        if len(X):
            model.predict(X[0])
            times=[]
            for i in range(min(500,len(X))):
                t=time.perf_counter(); model.predict(X[i]); times.append((time.perf_counter()-t)*1000)
            pd.DataFrame({"latency_ms":times}).describe().to_csv(
                tables/f"latency_{path.stem}.csv")
    print("Evaluation artefacts written. Review subgroup sample sizes and all target flags.")
if __name__=="__main__": main()
