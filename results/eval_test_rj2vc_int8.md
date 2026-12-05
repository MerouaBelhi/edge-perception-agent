**test split: 257 images, 101 labelled workers with a hard hat, 40 bare heads, 191 non-work headwear**

| Rules | Bare heads caught ↑ | Bare heads called 'helmet' ↓ | False alarms on hard hats ↓ | Hard hats recognised ↑ | Non-work headwear caught ↑ | Non-work headwear called 'helmet' ↓ |
|---|---:|---:|---:|---:|---:|---:|
| current rules | 55% | 2% | 17% | 62% | 77% | 1% |

Current rules, full breakdown (rows: label, columns: system decision; 'other' = not a hard hat):

| Label | helmet | no_helmet | other | unknown | person not detected |
|---|---:|---:|---:|---:|---:|
| helmet | 63 | 16 | 1 | 3 | 18 |
| no_helmet | 1 | 22 | 0 | 3 | 14 |
| other_headwear | 1 | 15 | 132 | 6 | 37 |
| unlabelled | 2 | 39 | 9 | 18 | 89 |

**Vests** (test split: 61 labelled vests, 87 without)

| Rules | Missing vests caught ↑ | Missing vests called 'vest' ↓ | False alarms on vests ↓ | Vests recognised ↑ |
|---|---:|---:|---:|---:|
| vest rules (default) | 64% | 0% | 7% | 44% |

Vest, default rules (rows: label, columns: system decision):

| Label | vest | no_vest | unknown | person not detected |
|---|---:|---:|---:|---:|
| vest | 27 | 4 | 22 | 8 |
| no_vest | 0 | 56 | 10 | 21 |
| unlabelled | 2 | 175 | 35 | 129 |

**Masks** (test split: 26 labelled masks, 69 without; masks are never inferred, only detected)

| Missing masks caught ↑ | Missing masks called 'mask' ↓ | False alarms on masks ↓ | Masks recognised ↑ |
|---:|---:|---:|---:|
| 43% | 0% | 0% | 69% |

| Label | mask | no_mask | unknown | person not detected |
|---|---:|---:|---:|---:|
| mask | 18 | 0 | 4 | 4 |
| no_mask | 0 | 30 | 35 | 4 |
| unlabelled | 0 | 2 | 242 | 150 |
