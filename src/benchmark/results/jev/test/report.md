# jev — test

- pipeline: `pipelines/jev/final`, regex: `None`
- config: `{"model": "jev-1.14.0", "code_sha": "1e0befc4a020", "variant": "V0S", "design_code_sha": "5f6e2cca5bf6", "design": {"kind": "word", "definition": "policy", "window": "value", "target": "marker", "phrasing": "part", "criteria": false, "language": "en", "pieces": false, "salt": "", "policy": "v2", "wording": "short"}, "config_sha": "765ee1e4b4ac", "skip_list": "skip_words.txt", "skip_sha": "d8504fc0f28d", "jev_min_score": 0.01, "jev_type": "PERSON_NAME", "cost": "real tokens when asked; cached answers: character estimate x 0.752"}`
- note: The chosen Jev system, run "jev" (design variant V0S, no regex): one Noul per distinct word value of the ticket, with no context and a short wording, asked over the ticket and redaction policy v2 (design.py). Words on skip_words.txt (59k forms written from general language knowledge, not from the data, then reviewed adversarially; exact match) are never asked. Every chunk takes its value's P(yes) as its score. No regex: on dev, regex v1 hard hits on top of Jev changed macro recall by -0.04 [-0.55, +0.33] points. Every span is typed PERSON_NAME: Jev was asked "PII or not", not which kind, and the type doesn't enter recall or FPR. cost_usd is what the ticket's request costs: real tokens when asked; for answers reused from the cache, the request's character estimate times V0S's measured real/estimated token ratio.
- tickets with a line: 1705 of 1705 (a ticket without a line counts as nothing redacted)

```
=== jev  |  split test: 1705 tickets  |  threshold 0.48 (from dev (chosen there, applied unchanged))  |  failed 0, missing 0, invalid spans 0
threshold transfer: ok (test macro recall and standalone FPR match dev within sampling noise)
cost/ticket $0.00038   latency/ticket 0.34s

recall macro  98.0 [97.5–98.5]   micro  99.5 [99.4–99.6]   relaxed macro (≥50% hidden)  99.8 [99.7–99.9]
standalone FPR   1.0 [0.9–1.1] (within the 1% budget)
safe tickets (PII tickets with no leak) 1276/1367 =  93.3 [92.0–94.7]   clean tickets with any redaction 221/338   redaction precision  89.0 [88.3–89.7]
non-PII tokens 944,518; redacted: spill 6,915 (0.7%, free), standalone decoy 3,778, standalone other 5,553
partial AUC (mean recall-within-budget over budgets 0–2%):  94.3 [93.5–95.1]  (threshold grid: the exact value is at most 0.10 points higher)
relaxed partial AUC (mean relaxed macro recall within budget over budgets 0–1%):  94.4 [93.1–95.5]

by gold type      items     recall [95% CI] strict  >=50%  chars values tickets
PERSON_NAME       18830   99.9 [99.8–100.0]   97.7   99.9   99.7   99.9    99.5
INFRASTRUCTURE     3429    99.6 [99.3–99.8]   99.6   99.6   99.8   99.1    98.9
EMAIL               947 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
ORGANISATION_ID     935   99.7 [99.2–100.0]   99.7   99.7   99.7   99.4    99.2
ONLINE_ID          1043   99.9 [99.7–100.0]   99.9   99.9   99.8   99.8    99.7
PHONE               749   99.7 [99.3–100.0]   96.8  100.0   99.4   99.6    99.5
FINANCIAL           655 100.0 [100.0–100.0]   93.9  100.0   99.7  100.0   100.0
GOVERNMENT_ID       489    96.5 [93.8–98.7]   96.1   99.8   98.7   96.3    95.8
CREDENTIAL          518   99.4 [98.4–100.0]   98.8  100.0   99.9   99.4    99.3
ADDRESS             496    85.1 [80.7–88.8]   70.4  100.0   97.3   82.8    80.4
DATE_OF_BIRTH       396    98.5 [97.2–99.5]   87.6   99.0   97.5   97.8    97.3
  recall: <= min(2, n/4) letters/digits left visible | strict: none visible | chars: share of letters/digits redacted
  values: every mention of the value protected | tickets: every item of this type in the ticket protected

by predicted type  spans touch PII token prec standalone tok share of loss
PERSON_NAME        49500      88.2       89.0           9331         100.0
  touch PII: spans overlapping any gold item | token prec: redacted tokens that are PII or spill

by source (top 15 by loss)  spans touch PII token prec standalone tok
jev                         49500      88.2       89.0           9331

slice hard: - 99.6% (n=26792)   url 100.0% (n=512)   identifier 98.0% (n=503)   test_data 98.4% (n=425)   url, personal part only 100.0% (n=256)   path 100.0% (n=255)

slice origin: cast 100.0% (n=12575)   model 99.8% (n=9013)   planned 98.4% (n=6899)

slice kind: identifier_name 98.3% (n=592)   path_login 100.0% (n=441)   address 84.8% (n=415)   hostname 100.0% (n=401)   edrpou 99.7% (n=393)   phone 100.0% (n=393)   dob 98.4% (n=365)   email_work 100.0% (n=272)   url_user_id 100.0% (n=259)   iban 100.0% (n=238)   contract 99.1% (n=214)   client_id 100.0% (n=205)   public_ip 98.5% (n=204)   card 100.0% (n=194)   private_ip 100.0% (n=176)   url_uuid 99.4% (n=175)   url_email 100.0% (n=168)   email_personal 100.0% (n=156)   rnokpp 100.0% (n=103)   end_user_ip 100.0% (n=84)   id_card 100.0% (n=79)   test_data_phone 100.0% (n=73)   unzr 100.0% (n=69)   conn_string 98.4% (n=64)   foreign_passport 100.0% (n=64)   ipv6 100.0% (n=62)   driver_licence 69.2% (n=52)   handle 100.0% (n=50)   user_id 100.0% (n=49)   passport_book 97.8% (n=46)   test_data_address 84.8% (n=46)   push_token 100.0% (n=40)   stripe_key 100.0% (n=40)   advertising_id 100.0% (n=38)   test_data_card 100.0% (n=38)   github_token 100.0% (n=37)   gitlab_token 100.0% (n=36)   google_api_key 100.0% (n=36)   telegram_token 100.0% (n=36)   test_data_email_work 100.0% (n=35)   test_data_email_personal 100.0% (n=34)   customer_uuid 1 of 29 missed   imei 0 of 29 missed   test_data_iban 0 of 28 missed   test_data_user_id 0 of 28 missed   bearer 0 of 27 missed   password_prose 0 of 27 missed   test_data_rnokpp 0 of 27 missed   test_data_dob 0 of 25 missed   aws_key 0 of 20 missed   jwt 0 of 20 missed   mac 0 of 20 missed   password_config 0 of 19 missed   slack_webhook 0 of 19 missed   test_data_end_user_ip 0 of 19 missed   test_data_mac 0 of 18 missed   url_login 0 of 18 missed   test_data_id_card 0 of 14 missed   test_data_driver_licence 0 of 8 missed   test_data_handle 0 of 7 missed   test_data_ipv6 0 of 6 missed   test_data_unzr 0 of 5 missed   test_data_passport_book 0 of 4 missed   test_data_customer_uuid 0 of 3 missed   test_data_foreign_passport 0 of 3 missed   test_data_imei 0 of 3 missed   test_data_advertising_id 0 of 1 missed

slice language: uk+en 99.5% (n=17379)   uk 99.7% (n=4061)   uk+ru/surzhyk 99.5% (n=1777)   en+uk 99.3% (n=1379)   uk+ru-quote 99.4% (n=1354)   en 99.8% (n=1296)   ru+en 99.2% (n=1241)

slice generator: gemini 99.6% (n=25789)   claude 99.2% (n=2698)

decoys destroyed (a standalone token redacted; +s = only spill, free), by kind:
unplanned/adjudicated 51/1680 +4s   order 18/615 +2s   invoice 45/493 +2s   datacenter 5/461 +1s   order_no 17/431   example_email 0/363   np_branch 73/336   role_email 19/326   doc_placeholder 29/321   txn_id 25/282   phone_mask 121/265   other_date 8/225   company_founded 8/215   hotline 110/197   iban_placeholder 95/178   version 7/175   test_card 99/174   ussd 11/170   unplanned/llm 23/169   unix_ts 0/168 +1s   masked_card 160/164   broadcast_mac 149/151   service_account 0/150   test_user 67/144   loopback 34/140   commit_sha 0/134   request_id 0/134   trace_id 0/134   aws_example 2/129   env_ref 4/125   product 0/124   public_dns 1/121   doc_ip 6/119   sample_name 73/115   placeholder 24/105   emulator_imei 101/101   public_site 25/96   company_bot 0/92   cdn_ip 6/89   famous 24/63   common_noun 0/55   unplanned/review_fix 1/3

type confusion (gold -> predicted, top 10): INFRASTRUCTURE->PERSON_NAME 3415, ONLINE_ID->PERSON_NAME 1042, EMAIL->PERSON_NAME 947, ORGANISATION_ID->PERSON_NAME 932, PHONE->PERSON_NAME 749, FINANCIAL->PERSON_NAME 655, CREDENTIAL->PERSON_NAME 518, ADDRESS->PERSON_NAME 496, GOVERNMENT_ID->PERSON_NAME 488, DATE_OF_BIRTH->PERSON_NAME 396

threshold sweep on this split (^ = threshold used; the best point on test is deliberately not marked)
        t  R mac  R mic  sa FPR  spill   prec   safe
    0.010  100.0  100.0  58.16%  1.48%   13.2  100.0
    0.050  100.0  100.0  32.74%  1.20%   20.8  100.0
    0.090  100.0  100.0  16.72%  1.01%   33.4   99.9
    0.130   99.9  100.0  10.75%  0.90%   43.5   99.6
    0.170   99.9  100.0   7.14%  0.84%   53.5   99.3
    0.210   99.9  100.0   4.82%  0.82%   62.9   99.3
    0.250   99.7   99.9   3.30%  0.79%   71.2   98.9
    0.290   99.5   99.9   2.38%  0.77%   77.3   98.4
    0.330   99.4   99.9   1.87%  0.76%   81.2   97.7
    0.350   99.3   99.8   1.70%  0.76%   82.6   97.2
    0.370   99.2   99.8   1.55%  0.75%   83.9   96.9
    0.390   99.1   99.8   1.42%  0.75%   85.0   96.5
    0.410   98.9   99.7   1.31%  0.74%   86.0   95.9
    0.420   98.8   99.7   1.27%  0.74%   86.4   95.8
    0.430   98.6   99.7   1.21%  0.74%   86.9   95.3
    0.440   98.5   99.6   1.16%  0.74%   87.4   94.7
    0.450   98.4   99.6   1.12%  0.74%   87.8   94.4
    0.470   98.2   99.6   1.03%  0.73%   88.7   94.1
 ^  0.480   98.0   99.5   0.99%  0.73%   89.0   93.3
    0.490   97.9   99.5   0.95%  0.73%   89.4   92.7
    0.500   97.8   99.4   0.90%  0.73%   89.8   92.2
    0.510   97.5   99.4   0.87%  0.73%   90.2   91.6
    0.520   97.3   99.3   0.83%  0.73%   90.5   91.0
    0.540   96.9   99.2   0.78%  0.72%   91.1   90.1
    0.560   96.7   99.2   0.71%  0.72%   91.8   89.1
    0.580   96.4   99.1   0.65%  0.71%   92.4   88.4
    0.600   96.1   99.0   0.59%  0.71%   93.0   87.3
    0.620   95.8   98.9   0.55%  0.71%   93.5   86.2
    0.630   95.5   98.8   0.53%  0.71%   93.7   85.1
    0.640   95.2   98.7   0.50%  0.70%   94.0   84.1
    0.660   94.7   98.6   0.46%  0.70%   94.5   81.9
    0.670   94.4   98.5   0.44%  0.70%   94.7   80.7
    0.680   94.0   98.3   0.43%  0.70%   94.9   79.4
    0.690   93.6   98.2   0.40%  0.69%   95.1   77.7
    0.700   93.1   98.0   0.39%  0.69%   95.2   75.9
    0.710   92.6   97.9   0.38%  0.69%   95.4   73.6
    0.720   92.0   97.6   0.35%  0.68%   95.7   72.2
    0.730   91.7   97.5   0.33%  0.68%   95.9   70.6
    0.740   91.2   97.3   0.32%  0.68%   96.1   68.7
    0.750   90.7   97.1   0.30%  0.68%   96.3   66.6
    0.760   90.3   96.8   0.29%  0.67%   96.4   64.4
    0.770   89.4   96.4   0.28%  0.67%   96.5   61.7
    0.780   88.8   96.1   0.26%  0.66%   96.7   58.7
    0.790   88.0   95.7   0.25%  0.66%   96.8   55.9
    0.800   87.5   95.2   0.24%  0.65%   97.0   52.8
    0.810   86.8   94.6   0.22%  0.64%   97.2   49.4
    0.820   86.2   94.1   0.21%  0.63%   97.3   45.9
    0.830   85.7   93.5   0.19%  0.62%   97.5   42.4
    0.840   84.9   92.5   0.18%  0.61%   97.6   37.7
    0.850   84.1   91.4   0.17%  0.59%   97.7   33.3
    0.860   83.2   90.2   0.17%  0.58%   97.8   28.8
    0.870   82.2   88.6   0.16%  0.56%   97.8   24.8
    0.880   81.0   86.4   0.15%  0.53%   97.9   21.4
    0.890   79.7   83.7   0.14%  0.50%   98.0   16.2
    0.900   78.2   80.6   0.12%  0.46%   98.2   13.2
    0.910   76.5   76.7   0.11%  0.42%   98.3    9.4
    0.920   74.0   71.4   0.10%  0.37%   98.4    7.0
    0.930   71.0   64.8   0.08%  0.30%   98.7    5.2
    0.940   67.1   56.5   0.05%  0.24%   98.9    3.6
    0.950   61.9   45.9   0.03%  0.17%   99.2    2.7
    0.960   55.6   33.8   0.02%  0.11%   99.3    1.8
    0.970   44.5   20.1   0.01%  0.05%   99.6    1.4
    0.980   28.1    8.6   0.00%  0.01%   99.5    0.6
    0.990    6.4    1.7   0.00%  0.00%   99.8    0.0

calibration (share of predicted spans touching gold PII, by score): 0.0–0.1 0.0% (n=281185)  0.1–0.2 0.2% (n=48648)  0.2–0.3 1.4% (n=13886)  0.3–0.4 6.1% (n=4760)  0.4–0.5 12.7% (n=3028)  0.5–0.6 16.0% (n=2251)  0.6–0.7 30.0% (n=1869)  0.7–0.8 57.1% (n=2280)  0.8–0.9 89.0% (n=6492)  0.9–1.0 98.6% (n=36060)
candidate ranking (every predicted span; positive = touches gold PII; 44560 pos / 355899 neg): ROC AUC  99.8 [99.8–99.8]   average precision  98.4 [98.2–98.6]
```
