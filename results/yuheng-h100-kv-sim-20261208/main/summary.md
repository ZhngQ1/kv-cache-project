## Accuracy by length (all depths)
| Format | 512 | 4,096 | 16,384 | 32,752 | Total |
| BF16 | 100/100 | 100/100 | 100/100 | 100/100 | 400/400 |
| FP8 | 100/100 | 100/100 | 100/100 | 99/100 | 399/400 |
| INT8 sim | 100/100 | 100/100 | 100/100 | 100/100 | 400/400 |
| INT4 sim | 64/100 | 15/100 | 13/100 | 3/100 | 95/400 |

## Accuracy by depth (all lengths)
| Format | 1% | 5% | 10% | 50% | 90% |
| BF16 | 80/80 | 80/80 | 80/80 | 80/80 | 80/80 |
| FP8 | 80/80 | 79/80 | 80/80 | 80/80 | 80/80 |
| INT8 sim | 80/80 | 80/80 | 80/80 | 80/80 | 80/80 |
| INT4 sim | 19/80 | 15/80 | 18/80 | 21/80 | 22/80 |

## INT4 sim: correct out of 20, length x depth
| Tokens | 1% | 5% | 10% | 50% | 90% |
| 512 | 12 | 9 | 14 | 14 | 15 |
| 4,096 | 3 | 4 | 1 | 4 | 3 |
| 16,384 | 3 | 2 | 3 | 3 | 2 |
| 32,752 | 1 | 0 | 0 | 0 | 2 |

## FP8: correct out of 20, length x depth
| Tokens | 1% | 5% | 10% | 50% | 90% |
| 512 | 20 | 20 | 20 | 20 | 20 |
| 4,096 | 20 | 20 | 20 | 20 | 20 |
| 16,384 | 20 | 20 | 20 | 20 | 20 |
| 32,752 | 20 | 19 | 20 | 20 | 20 |

## Paired against BF16
FP8: lost 1, gained 0, exact McNemar p=1; answers differ 1; first token differs 0; first-token log-prob differs 400/400; |dlogprob| median 0.0057, max 0.2354
INT8 sim: lost 0, gained 0, exact McNemar p=1; answers differ 0; first token differs 0; first-token log-prob differs 400/400; |dlogprob| median 0.0019, max 0.0530
INT4 sim: lost 305, gained 0, exact McNemar p=3.1e-92; answers differ 305; first token differs 54; first-token log-prob differs 400/400; |dlogprob| median 0.0447, max 0.6791

## INT4 sim failure types
right start, then wrong or repeated digits: 220 {512: 33, 4096: 77, 16384: 72, 32752: 38} e.g. ['2222222222222222', '2222222222222222', '2222222222222222'] (expected ['224906', '224906', '224906'])
no digit first (garbled): 50 {512: 0, 4096: 0, 16384: 13, 32752: 37} e.g. ['ascus155555555555555', 'ascus13595595', 'ascus135955555'] (expected ['213595', '213595', '213595'])
other: 21 {512: 0, 4096: 7, 16384: 0, 32752: 14} e.g. ['7079666666666666', '7076366666666666', '987797970'] (expected ['796366', '796366', '967970'])
six digits, wrong: 14 {512: 3, 4096: 1, 16384: 2, 32752: 8} e.g. ['854321', '794366', '190007'] (expected ['855071', '796366', '194007'])
wrong answers whose first character is the right first digit: 253

## Effective context (80% rule: every depth >= 80% at this and every shorter length)
BF16: 32752
FP8: 32752
INT8 sim: 32752
INT4 sim: below 512
