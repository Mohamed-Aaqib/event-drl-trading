# Labelling prompts

Run each in its own fresh Claude Code session opened in the project folder. Do not run them in the same session.

## 1. Training labels: 1,500 headlines (Claude Haiku 5.5, effort high)

```
You are labelling news headlines for a research dataset. Work only inside this project folder.

1. Read guides/LABELING.md in full first and follow it exactly. It defines the five labels, the tie-break order and the output format.

2. Your input is labels/to_label.csv: a header line (id,title) then 1,500 headlines, ids h0000 to h1499, one headline per line.
   Work in 10 batches of 150. Read each batch with the Read tool using these line offsets (line 1 is the header), limit 150:
   batch 01: offset 2    (h0000-h0149)    batch 06: offset 752  (h0750-h0899)
   batch 02: offset 152  (h0150-h0299)    batch 07: offset 902  (h0900-h1049)
   batch 03: offset 302  (h0300-h0449)    batch 08: offset 1052 (h1050-h1199)
   batch 04: offset 452  (h0450-h0599)    batch 09: offset 1202 (h1200-h1349)
   batch 05: offset 602  (h0600-h0749)    batch 10: offset 1352 (h1350-h1499)

3. Read every headline yourself and decide its label from the guide. Do NOT write or run any script, keyword rule, regex or model to assign labels; every label must be your own judgement of that headline. Headlines in other languages are labelled by their meaning.

4. After each batch, write labels/llm/batch_NN.csv (batch_01.csv ... batch_10.csv): first line id,label, then exactly 150 rows in the same order as the input. Labels must be one of: escalation, supply_disruption, sanctions, ceasefire, other. No other columns, no quotes, no blank lines.

5. If a batch file already exists with 150 rows, skip that batch, so the job can resume after an interruption.

6. Only open guides/LABELING.md, labels/to_label.csv and your own files in labels/llm/. Do not open labels/gold_to_label.csv, labels/gold_labels.csv, labels/gold_notes.md or labels/sample.csv.

7. When all 10 batches are written, verify with read-only commands (counting lines or ids is fine) that there are 1,500 rows in total, every id from h0000 to h1499 appears exactly once, and every label is one of the five. Fix any batch that fails. Then report the count of each label per batch and in total.
```

## 2. Reference labels: 100 headlines (Claude Opus 5.5)

```
You are creating the reference labels for a headline classifier. Another model labels a larger set independently; your labels are the yardstick it is scored against, so care and consistency matter more than speed. Work only inside this project folder.

1. Read guides/LABELING.md in full first and follow it exactly, including the tie-break order and the rules under "When more than one fits".

2. Your input is labels/gold_to_label.csv: a header line (id,title) then 100 headlines.

3. Label every headline yourself, one at a time, from the headline text only. Do NOT write or run any script, keyword rule or model to assign labels. Headlines in other languages are labelled by their meaning. Do not use outside knowledge of what happened on that date.

4. Write labels/gold_labels.csv: first line id,label, then exactly 100 rows in the same order and with the same ids as the input. Labels must be one of: escalation, supply_disruption, sanctions, ceasefire, other. No other columns, no quotes, no blank lines.

5. Write labels/gold_notes.md: one line per headline you found genuinely borderline, in the form
   `h0123 | chosen: sanctions | also considered: supply_disruption | reason: price cap, flows not stopped`
   Keep it to the real judgement calls, not every headline.

6. Do not open labels/to_label.csv, labels/sample.csv or anything in labels/llm/. Your labels must not be influenced by the other model's.

7. Finish by checking that gold_labels.csv has 100 rows, the same ids as the input, and only valid labels, then report the count of each label.
```
