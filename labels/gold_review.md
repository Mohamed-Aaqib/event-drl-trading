# Gold label review (100 reference headlines)

**Summary: 0 of 100 labels changed.** Every current label in `labels/gold_labels.csv` is a defensible reading under `guides/LABELING.md`. None contradicts a label definition, ignores the tie-break order (supply_disruption > sanctions > escalation > ceasefire > other) or breaks a "When more than one fits" rule.

Method: I labelled each headline myself from its text (non-English headlines in the original language) and the guide, then compared my label with the current one. No script, keyword rule or model assigned any label. Shell commands were used only to count rows, check ids and scan the encoding. Files read: `guides/LABELING.md`, `labels/gold_to_label.csv`, `labels/gold_labels.csv`, `labels/gold_notes.md`.

## Changes

None. `labels/gold_labels_reviewed.csv` has the same 100 ids, the same order and the same labels as `labels/gold_labels.csv`.

| id | headline | old label | new label | guide rule |
|---|---|---|---|---|
| (none) | | | | |

## Close calls kept unchanged

These are the genuinely contested cases. A careful annotator could pick the alternative, but the guide does not clearly decide against the current label.

| id | headline | kept label | alternative | why kept |
|---|---|---|---|---|
| h0067 | The Latest: Trump insists US can break Iran's grip on the Strait of Hormuz without allies' help \| Billings News | supply_disruption | escalation | "Iran's grip on the Strait of Hormuz" reports a chokepoint under Iranian control (guide: closing or threatening Hormuz is supply_disruption). Trump's threat to break it is escalation, but the tie-break puts supply_disruption first. Consistent with h1290. |
| h0136 | Cuban Government's Attempt to Mend Ties with U.S. Amid Rising Tensions | other | escalation | Unlike h0547 ("amid Taliban sweep"), the "amid" clause names no military action and the tensions are not said to be military. The reported event is diplomacy. |
| h0202 | When sanctions hit the wrong people | other | sanctions | Opinion about sanctions in general. Nothing is imposed, threatened, extended, evaded or lifted, so the sanctions definition is not met. |
| h0238 | Les armes israéliennes alimentent des atrocités en Afrique ("Israeli weapons fuel atrocities in Africa") | other | escalation | A general investigative claim. No specific arms delivery, attack or casualty is reported. "Do not guess." |
| h0381 | First aid trucks enter Gaza after nearly three months of Israel's blockade | other | sanctions, ceasefire | The event is aid entering, which is humanitarian aid (other). The blockade is background ("after ...") and is not one of the listed sanctions instruments. No truce is stated. |
| h0400 | No solution in sight for fuel crisis: Syrian regime runs oil sector amid Russian-Iranian exploitation | other | supply_disruption | Analysis of a chronic fuel shortage. No attack, chokepoint closure, export halt, OPEC+ cut or force majeure is reported. |
| h0418 | Gulf states, vulnerable but influential, seek to stop new Iran-Israel war | ceasefire | other, escalation | Diplomacy explicitly aimed at stopping a war mentions de-escalation, so the "general diplomacy is other" rule does not apply. No attack or threat is reported, so escalation does not apply. |
| h0427 | Ukraine-Russia war latest: Putin ignores coup in latest speech | other | escalation | Live-blog rule: the event after the colon is a speech. The "coup" is not described as military action. "Do not guess." |
| h0435 | «Forza, si torna a morire»: viaggio nella Libia senza tregua ("'Come on, it's back to dying': a journey through Libya without truce") | other | escalation | A reportage built around a quote. It implies renewed killing but names no attack, fighting or ceasefire collapse. Kept as other for consistency with h1010 "Yemen: Dying for a Solution". This is the weakest "other" in the set. |
| h0442 | Commentary: Iran retaliates against U.S., further stoking tensions | escalation | other | The piece is labelled "Commentary", but the headline reports a concrete retaliation. |
| h0534 | What incentive does Putin have to sign the Ukraine peace deal? | other | ceasefire | An analysis question. No talks, offer or signing is reported happening. Contrast h0392, which reports an action ("Trump updates ... peace deal effort") and is ceasefire. |
| h0594 | Trump's threat to impose higher tariffs on China pushes oil to five-month low | other | sanctions | Market rule: take the label of the cited event. A tariff threat is not on the guide's sanctions list (sanctions, embargoes, export controls, price caps, asset freezes, blacklisting). |
| h0638 | Zelenski: Donbass on täielikult hävitatud ("Zelensky: Donbas has been completely destroyed") | escalation | other | Reports destruction from fighting, not just an opinion. Contrast h0087, a threat assessment labelled other. |
| h0644 | US Blew Up Nord Stream Pipeline Because Ukraine War Wasn't Going Well for the West: Seymour Hersh | supply_disruption | other | Framed as an allegation, but the text reports a pipeline being blown up (guide: attacks on pipelines). |
| h0788 | Brazilian troops clear pro-Bolsonaro camp after protesters storm capital | other | escalation | A domestic protest camp cleared, with no armed conflict, fighting or casualties reported (guide: protests and domestic politics are other). Contrast h1326, where troops fire on a protest in Gaza and wound 24 (escalation). |
| h1149 | Nahost-Krieg: UN stellt Bericht zu Hamas-Terror vor \| Kölner Stadt-Anzeiger ("Middle East war: UN presents report on Hamas terror") | other | escalation | The event is a report being presented, not a terror attack. Same treatment as h1394. |
| h1213 | Termination of black sea grain initiative and global food security | supply_disruption | other | An essay-style title, but it asserts a concrete event: the grain shipping corridor was terminated (an export halt). Contrast h0202 and h0534, which assert no event. |
| h1302 | Semblant de retour à la normale à Gaza, la diplomatie au chevet de l'après ("A semblance of normality returns to Gaza; diplomacy tends to the aftermath") | ceasefire | other | A return to normality plus post-war diplomacy is de-escalation of an armed conflict. The wording is figurative but not vague. |
| h1398 | Strait of Hormuz Ceasefire Holds: US, Iran Agree to Doha Talks After Five Days of Strikes | ceasefire | escalation, supply_disruption | The event is the ceasefire holding and talks being agreed. The strikes are past background ("after"), the mirror image of h0377, where the ended ceasefire is the background. Hormuz is only the setting, and no closure or threat to shipping is reported. |
| h1425 | Here's the Latest on Libya as It Restarts Oil Output and Exports | other | supply_disruption | A restart ends a disruption. The guide counts "lifted" for sanctions but has no equivalent for supply_disruption. |
| h1489 | Day 356 of the Invasion of Ukraine: Bakhmut Closed to Civilians and Aid Groups - Sign of a Possible Withdrawal? - Novinite.com | escalation | other, ceasefire | The event after the colon is a front-line city closed to civilians and aid, which is a military measure. "Possible withdrawal?" is speculation, and escalation outranks ceasefire anyway. |

Also flagged as borderline in `gold_notes.md`, but settled by an explicit guide rule, so not counted as contested: h0015 (sanctions wins the tie-break), h0196 (an evacuation is humanitarian), h0239 (army regrouping is military; the rouble-payment demand is not stated as a supply cut), h0243, h0324 (a threat outranks a ceasefire plan), h0354, h0468, h0547 (an "amid" offensive makes it escalation by tie-break), h1026, h1203 and h1481 (meetings with no mention of de-escalation are other), h1326, h1394 (an arrest warrant is not a sanction).

## Data issues

None of these change a label. They affect how clean and representative the reference set is.

| id | headline | issue |
|---|---|---|
| h0453 | Early Edition: October 26, 2026 | Not a news headline: a newsletter edition title with no content. |
| h0565 | Full text: President Trump's 2020 RNC acceptance speech | A speech transcript, not a news report. Off-topic. |
| h0617 | "Iran was an Obstacle to Israeli Hegemony" - Juan Cole & Friends at Rutgers CSSR | A talk, event or video listing (speaker plus venue), not a news headline. |
| h1419 | MABUX: Bunker market this morning, Aug 24 | A recurring market-report template with no event. Not a news headline. |
| h0417 | Russia-Ukraine war: List of key events, day 563 | A template round-up title with no event. Uninformative (correctly other under the live-blog rule). |
| h1386 | Nyhetsstudio: Siste nytt - Ruskevær gir håp om lavere strømpris | Page furniture: a live news-studio wrapper ("News studio: Latest news") around an unrelated item ("Stormy weather raises hope of lower power prices"). |
| h1231 | Article: "Armenian Prime Minister Pashinyan's failed policy to remove Russia has no NATO guarantee" interview with Abraham Gaspay | Page metadata (the "Article:" prefix and the interview credit) wrapped around the real title. |
| h1203 | US VP Vance reportedly considering a face-to-face with a top Iranian official; NVDA said to preparing ousting CEO Huang - Newsquawk EU Market Open | A market-wrap title bundling two unrelated stories. The second clause is garbled ("said to preparing"), and a service name is appended. |
| h0530 | US President Trump warns that he won't hesitate to take military action against Iran; DXY awaits more Fed speak - Newsquawk EU Market Open | A market-wrap title bundling unrelated items, with a service name appended. The label comes from the Iran clause. |
| h0087 | Ukraine-Krieg im Liveticker: +++ 23:55 Tschechiens Außenminister: Russland für Jahrzehnte Gefahr für Europa +++ | Live-ticker furniture (a timestamp and `+++` markers) inside the title. |
| h0990 | MES/PSOL (Brazil): Lula's victory was a great democratic triumph against authoritarianism | A political organisation's statement, not a news report. |
| h0423 | Orbán Viktor: Aki nem lép egyszerre, vizsgálatot kap estére | Hungarian wordplay on a nursery rhyme ("whoever doesn't march in step gets an investigation by evening"). The meaning depends on cultural context, but every reading is domestic politics, so other is safe. |
| h0715 | Rentismo, del peor, por Humberto García Larralde | An opinion-column title plus byline. "Rentierism, of the worst kind" is uninformative on its own. |
| h0067, h0377, h0470, h1149, h1418, h1489, h0180, h0715 | Suffixes: "\| Billings News", "\| Humanitarian Crises News", "\| Ron Bousso", "\| Kölner Stadt-Anzeiger", "\| News, Sports, Jobs", "- Novinite.com", ", By Owei Lakemfa", ", por Humberto García Larralde" | Site-name, section or byline text appended to the headline. The labels are unaffected, but these tokens are noise a classifier can latch onto (for example "Humanitarian Crises News" on an escalation item). Worth stripping before training or scoring. |
| (file) | `labels/gold_to_label.csv` | Starts with a UTF-8 BOM (bytes EF BB BF). A reader that does not use `utf-8-sig` sees the header as `\ufeffid`. `gold_labels.csv` has no BOM. |

Checked and clean: no mojibake, replacement characters or HTML entities. 25 headlines are non-English (6 German, 6 French, 6 Spanish, 2 Dutch, and one each in Italian, Hungarian, Estonian, Albanian and Norwegian), and all their accented text is correctly encoded. No headline is truncated. There are no near-duplicates: h0910 and h1274 report the same kind of event (Iran–US tension, in Spanish and German), but the wording differs and both are consistently labelled escalation. No id is duplicated, and the ids and their order match between `gold_to_label.csv` and `gold_labels.csv`.

## Label counts

| label | before | after |
|---|---|---|
| escalation | 26 | 26 |
| supply_disruption | 5 | 5 |
| sanctions | 4 | 4 |
| ceasefire | 7 | 7 |
| other | 58 | 58 |
| **total** | **100** | **100** |

A note for scoring: with only 4 sanctions and 5 supply_disruption items, one disagreement moves that class's recall by 20 to 25 points. Per-class F1 for those two classes is noisy on this set.
