# jev+regex — test

- pipeline: `pipelines/jev/final_regex`, regex: `v1_rules`
- config: `{"model": "jev-1.14.0", "code_sha": "550f00042ee1", "variant": "V0S", "design_code_sha": "5f6e2cca5bf6", "design": {"kind": "word", "definition": "policy", "window": "value", "target": "marker", "phrasing": "part", "criteria": false, "language": "en", "pieces": false, "salt": "", "policy": "v2", "wording": "short"}, "config_sha": "765ee1e4b4ac", "skip_list": "skip_words.txt", "skip_sha": "d8504fc0f28d", "jev_min_score": 0.01, "jev_type": "type of an overlapping regex hit, else PERSON_NAME", "cost": "real tokens when asked; cached answers: character estimate x 0.752", "base_attempt": "final", "regex_kept": "hard hits only (score 1.0)", "final_sha": "0ab420a2fc44"}`
- note: Jev + regex, run "jev+regex" (a control, not the chosen system): the Jev spans of final/ unchanged, plus the regex hard hits (score 1.0); soft hits dropped. Jev spans take the type of a regex hit they overlap, else PERSON_NAME. Same answers and cache as final/, so on tickets it has run this asks nothing. cost_usd as final/'s (regex costs ~4 ms of CPU).
- tickets with a line: 1705 of 1705 (a ticket without a line counts as nothing redacted)

```
=== jev+regex  |  split test: 1705 tickets  |  threshold 0.49 (from dev (chosen there, applied unchanged))  |  failed 0, missing 0, invalid spans 0
threshold transfer: ok (test macro recall and standalone FPR match dev within sampling noise)
cost/ticket $0.00036   latency/ticket 0.01s

recall macro  98.0 [97.5–98.4]   micro  99.5 [99.4–99.6]   relaxed macro (≥50% hidden)  99.8 [99.7–99.9]
standalone FPR   1.0 [0.9–1.1] (within the 1% budget)
safe tickets (PII tickets with no leak) 1274/1367 =  93.2 [91.7–94.5]   clean tickets with any redaction 222/338   redaction precision  89.2 [88.4–89.9]
non-PII tokens 944,518; redacted: spill 7,104 (0.8%, free), standalone decoy 4,014, standalone other 5,269
partial AUC (mean recall-within-budget over budgets 0–2%):  92.5 [91.6–93.4]  (threshold grid: the exact value is at most 0.09 points higher)
relaxed partial AUC (mean relaxed macro recall within budget over budgets 0–1%):  90.3 [88.7–91.7]

by gold type      items     recall [95% CI] strict  >=50%  chars values tickets
PERSON_NAME       18830   99.9 [99.8–100.0]   98.7   99.9   99.8   99.9    99.4
INFRASTRUCTURE     3429    99.6 [99.2–99.8]   99.6   99.6   99.7   99.1    98.8
EMAIL               947 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
ORGANISATION_ID     935   99.8 [99.3–100.0]   99.8   99.8   99.8   99.7    99.6
ONLINE_ID          1043   99.9 [99.7–100.0]   99.9   99.9   99.8   99.8    99.7
PHONE               749 100.0 [100.0–100.0]   98.4  100.0   99.7  100.0   100.0
FINANCIAL           655 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
GOVERNMENT_ID       489    96.5 [93.8–98.7]   96.5   99.8   98.8   96.3    95.8
CREDENTIAL          518   99.6 [98.8–100.0]   99.0  100.0   99.9   99.7    99.6
ADDRESS             496    84.3 [79.8–88.3]   69.6  100.0   97.2   81.8    79.3
DATE_OF_BIRTH       396    98.2 [97.0–99.5]   87.4   99.0   97.3   97.4    96.8
  recall: <= min(2, n/4) letters/digits left visible | strict: none visible | chars: share of letters/digits redacted
  values: every mention of the value protected | tickets: every item of this type in the ticket protected

by predicted type  spans touch PII token prec standalone tok share of loss
PERSON_NAME        48522      88.5       88.3           8872          95.6
FINANCIAL           2306     100.0      100.0              0           0.0
EMAIL               1820      95.7       93.8            232           2.5
PHONE               1283      99.3       99.5              5           0.1
GOVERNMENT_ID        846      79.0       75.1            153           1.6
ORGANISATION_ID      783     100.0      100.0              0           0.0
CREDENTIAL           660     100.0      100.0              0           0.0
DATE_OF_BIRTH        243      93.0       96.4             21           0.2
  touch PII: spans overlapping any gold item | token prec: redacted tokens that are PII or spill

by source (top 15 by loss)  spans touch PII token prec standalone tok
jev                         49227      88.6       89.4           8932
regex:email                   930      93.7       93.7            232
regex:rnokpp                  232      54.3       54.3            106
regex:ua_name_patronymic     1466      97.3       97.3             78
regex:ua_document_series       91      50.5       63.4             45
regex:date_of_birth           115      98.3       96.3             21
regex:ua_phone_intl           423      98.8       99.5              5
regex:jira_mention           2243     100.0       99.9              2
regex:iban                    398     100.0      100.0              0
regex:edrpou                  392     100.0      100.0              0
regex:ua_surname_initials     236     100.0      100.0              0
regex:payment_card            229     100.0      100.0              0
regex:ua_id_card               74     100.0      100.0              0
regex:ua_unzr                  73     100.0      100.0              0
regex:auth_header              48     100.0      100.0              0

slice hard: - 99.5% (n=26792)   url 100.0% (n=512)   identifier 98.0% (n=503)   test_data 98.4% (n=425)   url, personal part only 100.0% (n=256)   path 100.0% (n=255)

slice origin: cast 99.9% (n=12575)   model 99.8% (n=9013)   planned 98.3% (n=6899)

slice kind: identifier_name 98.3% (n=592)   path_login 100.0% (n=441)   address 83.9% (n=415)   hostname 100.0% (n=401)   edrpou 100.0% (n=393)   phone 100.0% (n=393)   dob 98.1% (n=365)   email_work 100.0% (n=272)   url_user_id 100.0% (n=259)   iban 100.0% (n=238)   contract 99.1% (n=214)   client_id 100.0% (n=205)   public_ip 98.0% (n=204)   card 100.0% (n=194)   private_ip 100.0% (n=176)   url_uuid 99.4% (n=175)   url_email 100.0% (n=168)   email_personal 100.0% (n=156)   rnokpp 100.0% (n=103)   end_user_ip 100.0% (n=84)   id_card 100.0% (n=79)   test_data_phone 100.0% (n=73)   unzr 100.0% (n=69)   conn_string 100.0% (n=64)   foreign_passport 100.0% (n=64)   ipv6 100.0% (n=62)   driver_licence 69.2% (n=52)   handle 100.0% (n=50)   user_id 100.0% (n=49)   passport_book 97.8% (n=46)   test_data_address 84.8% (n=46)   push_token 100.0% (n=40)   stripe_key 100.0% (n=40)   advertising_id 100.0% (n=38)   test_data_card 100.0% (n=38)   github_token 100.0% (n=37)   gitlab_token 100.0% (n=36)   google_api_key 100.0% (n=36)   telegram_token 100.0% (n=36)   test_data_email_work 100.0% (n=35)   test_data_email_personal 100.0% (n=34)   customer_uuid 1 of 29 missed   imei 0 of 29 missed   test_data_iban 0 of 28 missed   test_data_user_id 0 of 28 missed   bearer 0 of 27 missed   password_prose 0 of 27 missed   test_data_rnokpp 0 of 27 missed   test_data_dob 0 of 25 missed   aws_key 0 of 20 missed   jwt 0 of 20 missed   mac 0 of 20 missed   password_config 0 of 19 missed   slack_webhook 0 of 19 missed   test_data_end_user_ip 0 of 19 missed   test_data_mac 0 of 18 missed   url_login 0 of 18 missed   test_data_id_card 0 of 14 missed   test_data_driver_licence 0 of 8 missed   test_data_handle 0 of 7 missed   test_data_ipv6 0 of 6 missed   test_data_unzr 0 of 5 missed   test_data_passport_book 0 of 4 missed   test_data_customer_uuid 0 of 3 missed   test_data_foreign_passport 0 of 3 missed   test_data_imei 0 of 3 missed   test_data_advertising_id 0 of 1 missed

slice language: uk+en 99.5% (n=17379)   uk 99.6% (n=4061)   uk+ru/surzhyk 99.5% (n=1777)   en+uk 99.3% (n=1379)   uk+ru-quote 99.3% (n=1354)   en 99.8% (n=1296)   ru+en 99.0% (n=1241)

slice generator: gemini 99.5% (n=25789)   claude 99.2% (n=2698)

decoys destroyed (a standalone token redacted; +s = only spill, free), by kind:
unplanned/adjudicated 94/1680 +4s   order 14/615 +2s   invoice 45/493 +2s   datacenter 5/461 +1s   order_no 17/431   example_email 0/363   np_branch 63/336   role_email 19/326   doc_placeholder 151/321   txn_id 25/282   phone_mask 118/265   other_date 6/225   company_founded 8/215   hotline 110/197   iban_placeholder 89/178   version 7/175   test_card 97/174   ussd 10/170   unplanned/llm 23/169   unix_ts 0/168 +1s   masked_card 155/164   broadcast_mac 149/151   service_account 0/150   test_user 67/144   loopback 31/140   commit_sha 0/134   request_id 0/134   trace_id 0/134   aws_example 2/129   env_ref 3/125   product 0/124   public_dns 1/121   doc_ip 6/119   sample_name 86/115   placeholder 24/105   emulator_imei 101/101   public_site 21/96   company_bot 0/92   cdn_ip 6/89   famous 24/63   common_noun 0/55   unplanned/review_fix 1/3

type confusion (gold -> predicted, top 10): INFRASTRUCTURE->PERSON_NAME 3387, ONLINE_ID->PERSON_NAME 1035, ORGANISATION_ID->PERSON_NAME 545, ADDRESS->PERSON_NAME 496, PHONE->PERSON_NAME 331, DATE_OF_BIRTH->PERSON_NAME 283, CREDENTIAL->PERSON_NAME 201, GOVERNMENT_ID->PERSON_NAME 169, EMAIL->PERSON_NAME 77, FINANCIAL->PERSON_NAME 30

threshold sweep on this split (^ = threshold used; the best point on test is deliberately not marked)
        t  R mac  R mic  sa FPR  spill   prec   safe
    0.010  100.0  100.0  58.00%  1.66%   13.5  100.0
    0.050  100.0  100.0  32.60%  1.36%   21.2  100.0
    0.090  100.0  100.0  16.63%  1.12%   33.8   99.9
    0.130  100.0  100.0  10.72%  0.96%   43.8   99.8
    0.170   99.9  100.0   7.14%  0.88%   53.6   99.5
    0.210   99.9  100.0   4.84%  0.84%   63.0   99.5
    0.250   99.7   99.9   3.32%  0.82%   71.2   99.0
    0.290   99.6   99.9   2.41%  0.80%   77.2   98.5
    0.320   99.5   99.9   2.02%  0.79%   80.2   98.2
    0.340   99.4   99.9   1.82%  0.78%   81.8   97.9
    0.350   99.3   99.8   1.73%  0.78%   82.4   97.4
    0.360   99.3   99.8   1.65%  0.78%   83.1   97.3
    0.380   99.2   99.8   1.51%  0.77%   84.3   96.9
    0.400   99.1   99.8   1.40%  0.77%   85.3   96.6
    0.420   98.9   99.7   1.30%  0.77%   86.2   96.0
    0.430   98.7   99.7   1.25%  0.76%   86.7   95.6
    0.440   98.5   99.6   1.19%  0.76%   87.2   95.0
    0.460   98.4   99.6   1.10%  0.76%   88.0   94.7
    0.470   98.3   99.6   1.06%  0.76%   88.4   94.4
    0.480   98.1   99.5   1.02%  0.75%   88.8   93.7
 ^  0.490   98.0   99.5   0.98%  0.75%   89.2   93.2
    0.500   97.8   99.5   0.94%  0.75%   89.6   92.7
    0.510   97.6   99.4   0.90%  0.75%   89.9   92.1
    0.520   97.3   99.4   0.87%  0.75%   90.2   91.5
    0.540   97.0   99.3   0.82%  0.75%   90.8   90.6
    0.560   96.7   99.2   0.75%  0.74%   91.5   89.8
    0.580   96.5   99.1   0.69%  0.74%   92.1   89.1
    0.600   96.2   99.0   0.64%  0.73%   92.6   87.9
    0.620   96.0   99.0   0.59%  0.73%   93.1   87.1
    0.630   95.7   98.9   0.57%  0.73%   93.3   86.2
    0.640   95.4   98.8   0.55%  0.73%   93.6   85.2
    0.650   95.2   98.8   0.52%  0.73%   93.9   84.7
    0.670   94.6   98.6   0.48%  0.72%   94.3   82.9
    0.680   94.2   98.5   0.47%  0.72%   94.4   81.8
    0.690   93.9   98.4   0.45%  0.72%   94.6   80.5
    0.700   93.3   98.3   0.44%  0.72%   94.8   78.9
    0.710   92.9   98.1   0.42%  0.71%   94.9   77.2
    0.720   92.3   97.9   0.40%  0.71%   95.2   75.9
    0.730   92.1   97.8   0.38%  0.70%   95.4   74.7
    0.740   91.6   97.7   0.36%  0.70%   95.6   73.5
    0.750   91.2   97.5   0.35%  0.70%   95.8   72.3
    0.760   90.9   97.4   0.34%  0.70%   95.9   71.0
    0.770   90.0   97.1   0.32%  0.69%   96.0   69.0
    0.780   89.4   96.9   0.31%  0.69%   96.2   67.4
    0.790   88.7   96.6   0.30%  0.68%   96.3   65.4
    0.800   88.3   96.3   0.29%  0.68%   96.4   63.4
    0.810   87.7   96.0   0.27%  0.66%   96.6   60.6
    0.820   87.3   95.7   0.26%  0.66%   96.8   58.2
    0.830   86.8   95.3   0.24%  0.65%   96.9   55.7
    0.850   85.8   94.0   0.22%  0.62%   97.1   49.2
    0.860   85.0   93.1   0.22%  0.61%   97.2   45.3
    0.870   84.3   92.0   0.21%  0.58%   97.3   39.9
    0.880   83.6   90.5   0.20%  0.55%   97.3   35.3
    0.890   82.6   88.5   0.19%  0.53%   97.4   29.6
    0.900   81.5   86.0   0.17%  0.49%   97.6   24.4
    0.910   80.1   82.9   0.16%  0.44%   97.6   17.6
    0.920   78.5   78.6   0.15%  0.39%   97.7   13.2
    0.930   76.4   73.1   0.13%  0.33%   97.9    9.4
    0.940   73.6   66.0   0.10%  0.27%   98.2    6.5
    0.950   69.7   56.6   0.09%  0.20%   98.3    4.0
    0.960   65.2   45.7   0.07%  0.14%   98.2    3.1
    0.970   58.3   32.9   0.06%  0.08%   98.0    2.4
    0.980   50.7   23.4   0.06%  0.05%   97.3    2.0
    0.990   42.7   20.0   0.05%  0.03%   97.1    1.8
    1.000   41.3   19.6   0.05%  0.03%   97.0    1.7

calibration (share of predicted spans touching gold PII, by score): 0.0–0.1 0.0% (n=281185)  0.1–0.2 0.2% (n=48648)  0.2–0.3 1.4% (n=13886)  0.3–0.4 6.1% (n=4760)  0.4–0.5 12.7% (n=3028)  0.5–0.6 16.0% (n=2251)  0.6–0.7 30.0% (n=1869)  0.7–0.8 57.1% (n=2280)  0.8–0.9 89.0% (n=6492)  0.9–1.0 98.3% (n=43296)
candidate ranking (every predicted span; positive = touches gold PII; 51539 pos / 356156 neg): ROC AUC  99.8 [99.8–99.8]   average precision  97.5 [97.1–97.9]
```
