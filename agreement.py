"""Check how often the LLM judge agrees with YOUR labels.

1. Open pairs_verify.csv in Google Sheets or Excel.
2. For 20 rows, read the sentence and the abstract, and type PASS or FAIL in the my_label column.
   Don't look at the judge column while you label.
3. Save as CSV, then run:  python agreement.py pairs_verify.csv
"""
import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "pairs_verify.csv"
rows = [r for r in csv.DictReader(open(path)) if r["my_label"].strip().upper() in ("PASS", "FAIL")]
if not rows:
    sys.exit("No labelled rows yet. Fill the my_label column with PASS or FAIL first.")

me = [r["my_label"].strip().upper() for r in rows]
jd = [r["judge"].strip().upper() for r in rows]
both_pass = sum(m == "PASS" and j == "PASS" for m, j in zip(me, jd))
both_fail = sum(m == "FAIL" and j == "FAIL" for m, j in zip(me, jd))
my_pass, my_fail = me.count("PASS"), me.count("FAIL")

print(f"Labelled pairs:     {len(rows)}")
print(f"Overall agreement:  {(both_pass + both_fail) / len(rows):.0%}")
if my_pass:
    print(f"On my PASSes:       judge also said PASS {both_pass / my_pass:.0%} of the time ({both_pass}/{my_pass})")
if my_fail:
    print(f"On my FAILs:        judge also said FAIL {both_fail / my_fail:.0%} of the time ({both_fail}/{my_fail})")
print("\nDisagreements (read these — they show where the judge's rule needs work):")
for r, m, j in zip(rows, me, jd):
    if m != j:
        print(f"- {r['question_id']} [{r['paper_id']}] you={m} judge={j}: {r['sentence'][:110]}")
