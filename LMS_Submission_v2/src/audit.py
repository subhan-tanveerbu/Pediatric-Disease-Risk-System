import argparse
from pathlib import Path
import pandas as pd
from .config import RAW_DIR, REPORT_DIR, AGE_MAX
from .data_loader import read_split

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--max-rows",type=int,default=None)
    args=ap.parse_args()
    out=REPORT_DIR/"tables"; out.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for split in ["train","validate","test"]:
        df=read_split(RAW_DIR,split,args.max_rows)
        df["AGE"]=pd.to_numeric(df["AGE"],errors="coerce")
        pediatric=df[df.AGE<=AGE_MAX].copy()
        print(f"{split}: original={len(df):,}, age<=12={len(pediatric):,}, "
              f"missing_age={df.AGE.isna().sum():,}, classes={pediatric.PATHOLOGY.nunique()}")
        counts=pediatric.PATHOLOGY.value_counts().rename_axis("pathology").reset_index(name="count")
        counts["split"]=split
        summaries.append(counts)
    result=pd.concat(summaries,ignore_index=True)
    result.to_csv(out/"pediatric_class_support.csv",index=False)
    print(result.pivot(index="pathology",columns="split",values="count").fillna(0).to_string())
    min_count=result[result.split=="train"]["count"].min()
    if pd.notna(min_count) and min_count<5:
        print("WARNING: at least one pediatric training class has <5 records; 5-fold stratified CV may be invalid.")
if __name__=="__main__": main()
