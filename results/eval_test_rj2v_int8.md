**test split: 257 images, 101 labelled workers with a hard hat, 40 bare heads, 191 non-work headwear**

| Rules | Bare heads caught ↑ | Bare heads called 'helmet' ↓ | False alarms on hard hats ↓ | Hard hats recognised ↑ | Non-work headwear caught ↑ | Non-work headwear called 'helmet' ↓ |
|---|---:|---:|---:|---:|---:|---:|
| current rules | 57% | 0% | 14% | 62% | 80% | 1% |

Current rules, full breakdown (rows: label, columns: system decision; 'other' = not a hard hat):

| Label | helmet | no_helmet | other | unknown | person not detected |
|---|---:|---:|---:|---:|---:|
| helmet | 63 | 14 | 0 | 5 | 19 |
| no_helmet | 0 | 23 | 0 | 2 | 15 |
| other_headwear | 1 | 14 | 139 | 6 | 31 |
| unlabelled | 1 | 35 | 11 | 17 | 93 |

**Vests** (test split: 61 labelled vests, 87 without)

| Rules | Missing vests caught ↑ | Missing vests called 'vest' ↓ | False alarms on vests ↓ | Vests recognised ↑ |
|---|---:|---:|---:|---:|
| vest rules (default) | 60% | 1% | 8% | 49% |

Vest, default rules (rows: label, columns: system decision):

| Label | vest | no_vest | unknown | person not detected |
|---|---:|---:|---:|---:|
| vest | 30 | 5 | 18 | 8 |
| no_vest | 1 | 52 | 10 | 24 |
| unlabelled | 2 | 176 | 37 | 126 |

**Masks** (test split: 26 labelled masks, 69 without; masks are never inferred, only detected)

| Missing masks caught ↑ | Missing masks called 'mask' ↓ | False alarms on masks ↓ | Masks recognised ↑ |
|---:|---:|---:|---:|
| 35% | 0% | 0% | 69% |

| Label | mask | no_mask | unknown | person not detected |
|---|---:|---:|---:|---:|
| mask | 18 | 0 | 3 | 5 |
| no_mask | 0 | 24 | 39 | 6 |
| unlabelled | 0 | 1 | 246 | 147 |
