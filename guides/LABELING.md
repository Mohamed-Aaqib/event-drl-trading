# Headline labelling guide

Each headline gets exactly one label. Judge it **only from the headline text**, in whatever language it is written.
Do not use outside knowledge of what happened that day: the classifier trained on these labels will only ever see the text.

The question to ask: *what does this headline report happening, as it bears on war, oil or defence?*

## Labels

| label | use when the headline reports | examples |
|---|---|---|
| `escalation` | military action or rising military tension: attacks, strikes, shelling, fighting, casualties from fighting, terror attacks, mobilisation, troop deployments, threats of force or retaliation, arms deliveries and military aid, a ceasefire breaking down | "Russia launches massive missile strike on Kyiv"; "Iran vows revenge after general killed"; "US to send more Patriot systems to Ukraine" |
| `supply_disruption` | physical disruption, or a direct threat of it, to oil, gas or commodity supply or shipping: attacks on pipelines, refineries, oil fields or tankers; closing or threatening chokepoints (Hormuz, Red Sea, Bosphorus); export halts; OPEC+ production cuts; force majeure | "Houthi missile hits tanker in Red Sea"; "Drone attack sets Russian refinery ablaze"; "Iran threatens to close Strait of Hormuz" |
| `sanctions` | sanctions, embargoes, export controls, oil price caps, asset freezes, blacklisting: imposed, threatened, extended, evaded or lifted | "EU agrees ninth sanctions package on Russia"; "US eases Venezuela oil sanctions"; "G7 price cap on Russian crude takes effect" |
| `ceasefire` | de-escalation of an armed conflict: ceasefires, truces, peace talks or deals, prisoner or hostage exchanges, troop withdrawals | "Israel and Hamas agree four-day truce"; "Ukraine and Russia swap 200 prisoners" |
| `other` | anything else: analysis, opinion, explainers, domestic politics, elections, protests, humanitarian aid, general diplomacy, market commentary with no concrete event, live-blog titles with no event, unrelated stories | "Untangling the conflict in Libya"; "GENERAL ELECTION 2019: Your letters"; "What a Trump presidency means for NATO" |

## When more than one fits

Take the first that applies: `supply_disruption` > `sanctions` > `escalation` > `ceasefire` > `other`.

- An attack aimed at oil, gas or shipping infrastructure is `supply_disruption`, not `escalation`.
- An oil price cap or oil embargo is `sanctions`, unless the headline says flows have actually stopped.
- A ceasefire collapsing, being violated or rejected is `escalation`.
- Peace talks that are only "planned" or "considered" still count as `ceasefire`; general diplomatic meetings with no mention of de-escalation are `other`.
- Market headlines ("Oil jumps 4% ...") take the label of the concrete event they cite ("... after drone strike on Saudi plant" -> `supply_disruption`). With no concrete event ("... on Middle East worries") they are `other`.
- Live blogs ("Russia-Ukraine war live: ...") are labelled by the event after the colon; with no event, `other`.
- Vague, truncated or uninformative headlines are `other`. Do not guess.

## Output format

Plain CSV, UTF-8, header `id,label`, one row per input headline in the same order as the input, the label written exactly as one of:
`escalation`, `supply_disruption`, `sanctions`, `ceasefire`, `other`. No extra columns, no quotes, no blank lines.

| who | reads | writes |
|---|---|---|
| training labels (1,500) | `labels/to_label.csv` | `labels/llm/batch_01.csv` ... `labels/llm/batch_10.csv` |
| reference labels (100) | `labels/gold_to_label.csv` | `labels/gold_labels.csv` and `labels/gold_notes.md` |

The two sets are labelled independently: whoever labels one set must not open the other set's input or output files.
