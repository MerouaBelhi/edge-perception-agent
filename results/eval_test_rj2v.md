**test split: 257 images, 101 labelled workers with a hard hat, 40 bare heads, 191 non-work headwear**

| Rules | Bare heads caught ↑ | Bare heads called 'helmet' ↓ | False alarms on hard hats ↓ | Hard hats recognised ↑ | Non-work headwear caught ↑ | Non-work headwear called 'helmet' ↓ |
|---|---:|---:|---:|---:|---:|---:|
| current rules | 60% | 0% | 3% | 80% | 77% | 2% |

Current rules, full breakdown (rows: label, columns: system decision; 'other' = not a hard hat):

| Label | helmet | no_helmet | other | unknown | person not detected |
|---|---:|---:|---:|---:|---:|
| helmet | 81 | 3 | 0 | 1 | 16 |
| no_helmet | 0 | 24 | 0 | 2 | 14 |
| other_headwear | 3 | 10 | 137 | 3 | 38 |
| unlabelled | 3 | 31 | 12 | 19 | 92 |

**Vests** (test split: 61 labelled vests, 87 without)

| Rules | Missing vests caught ↑ | Missing vests called 'vest' ↓ | False alarms on vests ↓ | Vests recognised ↑ |
|---|---:|---:|---:|---:|
| vest rules (default) | 70% | 0% | 0% | 66% |

Vest, default rules (rows: label, columns: system decision):

| Label | vest | no_vest | unknown | person not detected |
|---|---:|---:|---:|---:|
| vest | 40 | 0 | 13 | 8 |
| no_vest | 0 | 61 | 7 | 19 |
| unlabelled | 2 | 171 | 35 | 133 |

**Masks** (test split: 26 labelled masks, 69 without; masks are never inferred, only detected)

| Missing masks caught ↑ | Missing masks called 'mask' ↓ | False alarms on masks ↓ | Masks recognised ↑ |
|---:|---:|---:|---:|
| 65% | 0% | 0% | 73% |

| Label | mask | no_mask | unknown | person not detected |
|---|---:|---:|---:|---:|
| mask | 19 | 0 | 3 | 4 |
| no_mask | 0 | 45 | 19 | 5 |
| unlabelled | 0 | 1 | 242 | 151 |
