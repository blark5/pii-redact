# jev — dev

- pipeline: `pipelines/jev/final`, regex: `None`
- config: `{"model": "jev-1.14.0", "code_sha": "1e0befc4a020", "variant": "V0S", "design_code_sha": "5f6e2cca5bf6", "design": {"kind": "word", "definition": "policy", "window": "value", "target": "marker", "phrasing": "part", "criteria": false, "language": "en", "pieces": false, "salt": "", "policy": "v2", "wording": "short"}, "config_sha": "765ee1e4b4ac", "skip_list": "skip_words.txt", "skip_sha": "d8504fc0f28d", "jev_min_score": 0.01, "jev_type": "PERSON_NAME", "cost": "real tokens when asked; cached answers: character estimate x 0.752"}`
- note: The chosen Jev system, run "jev" (design variant V0S, no regex): one Noul per distinct word value of the ticket, with no context and a short wording, asked over the ticket and redaction policy v2 (design.py). Words on skip_words.txt (59k forms written from general language knowledge, not from the data, then reviewed adversarially; exact match) are never asked. Every chunk takes its value's P(yes) as its score. No regex: on dev, regex v1 hard hits on top of Jev changed macro recall by -0.04 [-0.55, +0.33] points. Every span is typed PERSON_NAME: Jev was asked "PII or not", not which kind, and the type doesn't enter recall or FPR. cost_usd is what the ticket's request costs: real tokens when asked; for answers reused from the cache, the request's character estimate times V0S's measured real/estimated token ratio.
- tickets with a line: 732 of 732 (a ticket without a line counts as nothing redacted)

```
=== jev  |  split dev: 732 tickets  |  threshold 0.48 (chosen on dev (best macro recall within 1% loss))  |  failed 0, missing 0, invalid spans 0
cost/ticket $0.00039   latency/ticket 0.11s

recall macro  98.1 [97.2–98.8]   micro  99.5 [99.3–99.7]   relaxed macro (≥50% hidden)  99.5 [98.9–99.9]
standalone FPR   1.0 [0.9–1.1] (within the 1% budget)
safe tickets (PII tickets with no leak) 553/587 =  94.2 [92.0–95.9]   clean tickets with any redaction 92/145   redaction precision  89.1 [88.2–90.2]
non-PII tokens 404,579; redacted: spill 2,954 (0.7%, free), standalone decoy 1,725, standalone other 2,216
partial AUC (mean recall-within-budget over budgets 0–2%):  93.7 [92.4–94.9]  (threshold grid: the exact value is at most 0.09 points higher)
relaxed partial AUC (mean relaxed macro recall within budget over budgets 0–1%):  93.2 [91.1–95.1]

by gold type      items     recall [95% CI] strict  >=50%  chars values tickets
PERSON_NAME        8235  100.0 [99.9–100.0]   97.9  100.0   99.7  100.0    99.6
INFRASTRUCTURE     1417    99.7 [99.4–99.9]   99.7   99.7   99.8   99.2    98.9
EMAIL               387   99.5 [98.1–100.0]   99.5   99.5   99.5   99.6    99.5
ORGANISATION_ID     427    96.0 [90.3–99.8]   96.0   96.0   96.3   95.4    96.6
ONLINE_ID           491 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
PHONE               317    98.7 [97.3–99.7]   96.5  100.0   99.3   98.0    97.8
FINANCIAL           257 100.0 [100.0–100.0]   96.1  100.0   99.8  100.0   100.0
GOVERNMENT_ID       257   96.5 [91.4–100.0]   96.1  100.0   98.8   97.7    97.3
CREDENTIAL          213 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
ADDRESS             183    89.6 [84.2–94.1]   77.0  100.0   97.8   85.8    83.0
DATE_OF_BIRTH       181   98.9 [96.2–100.0]   80.1   98.9   96.9   98.3    99.0
  recall: <= min(2, n/4) letters/digits left visible | strict: none visible | chars: share of letters/digits redacted
  values: every mention of the value protected | tickets: every item of this type in the ticket protected

by predicted type  spans touch PII token prec standalone tok share of loss
PERSON_NAME        21276      88.5       89.1           3941         100.0
  touch PII: spans overlapping any gold item | token prec: redacted tokens that are PII or spill

by source (top 15 by loss)  spans touch PII token prec standalone tok
jev                         21276      88.5       89.1           3941

slice hard: - 99.5% (n=11647)   test_data 98.7% (n=225)   url 99.5% (n=192)   identifier 100.0% (n=191)   path 100.0% (n=110)   url, personal part only 100.0% (n=96)

slice origin: cast 100.0% (n=5684)   model 99.5% (n=3812)   planned 98.6% (n=2869)

slice kind: identifier_name 100.0% (n=205)   edrpou 97.8% (n=185)   path_login 100.0% (n=170)   hostname 100.0% (n=159)   phone 98.7% (n=152)   dob 99.3% (n=146)   address 88.9% (n=135)   email_work 98.0% (n=101)   iban 100.0% (n=96)   url_user_id 99.0% (n=96)   card 100.0% (n=88)   public_ip 98.8% (n=83)   client_id 100.0% (n=81)   private_ip 100.0% (n=81)   email_personal 100.0% (n=80)   rnokpp 100.0% (n=77)   contract 98.7% (n=76)   url_uuid 100.0% (n=57)   user_id 100.0% (n=51)   end_user_ip 100.0% (n=44)   test_data_phone 100.0% (n=39)   url_email 100.0% (n=38)   id_card 100.0% (n=37)   conn_string 100.0% (n=35)   test_data_dob 100.0% (n=33)   unzr 0 of 25 missed   foreign_passport 0 of 23 missed   handle 0 of 23 missed   test_data_address 3 of 23 missed   url_login 0 of 23 missed   driver_licence 9 of 22 missed   gitlab_token 0 of 21 missed   passport_book 0 of 21 missed   test_data_email_work 0 of 21 missed   test_data_user_id 0 of 20 missed   telegram_token 0 of 18 missed   advertising_id 0 of 17 missed   github_token 0 of 17 missed   test_data_rnokpp 0 of 17 missed   customer_uuid 0 of 16 missed   aws_key 0 of 15 missed   google_api_key 0 of 15 missed   push_token 0 of 15 missed   ipv6 0 of 14 missed   jwt 0 of 14 missed   test_data_card 0 of 13 missed   test_data_iban 0 of 13 missed   password_config 0 of 12 missed   password_prose 0 of 12 missed   test_data_end_user_ip 0 of 12 missed   slack_webhook 0 of 11 missed   bearer 0 of 10 missed   imei 0 of 10 missed   test_data_driver_licence 0 of 10 missed   stripe_key 0 of 9 missed   test_data_email_personal 0 of 9 missed   test_data_unzr 0 of 9 missed   mac 0 of 8 missed   test_data_imei 0 of 3 missed   test_data_foreign_passport 0 of 2 missed   test_data_passport_book 0 of 1 missed

slice language: uk+en 99.6% (n=7469)   uk 98.8% (n=1735)   uk+ru/surzhyk 100.0% (n=805)   ru+en 98.7% (n=620)   en+uk 99.8% (n=604)   en 99.8% (n=588)   uk+ru-quote 100.0% (n=544)

slice generator: gemini 99.6% (n=11229)   claude 98.3% (n=1136)

decoys destroyed (a standalone token redacted; +s = only spill, free), by kind:
unplanned/adjudicated 26/863 +1s   order 9/292   invoice 25/194 +2s   example_email 2/138   doc_placeholder 7/137   phone_mask 51/135   role_email 21/129   order_no 13/126   datacenter 2/125   np_branch 17/119   masked_card 101/109   other_date 1/105   hotline 49/97   version 2/96   company_founded 0/93   test_user 32/91   txn_id 6/89   iban_placeholder 43/86   request_id 0/84   unplanned/llm 9/81   service_account 1/78   test_card 32/78   unix_ts 0/76   product 0/75   broadcast_mac 65/65   ussd 0/65   commit_sha 0/64   company_bot 0/64   trace_id 0/61   emulator_imei 60/60   sample_name 41/55   public_site 11/54   public_dns 1/50   doc_ip 0/49   loopback 9/48   aws_example 1/47   cdn_ip 5/46   placeholder 22/46   env_ref 3/35   famous 11/34   common_noun 0/16   unplanned/review_fix 3/3

type confusion (gold -> predicted, top 10): INFRASTRUCTURE->PERSON_NAME 1413, ONLINE_ID->PERSON_NAME 491, ORGANISATION_ID->PERSON_NAME 410, EMAIL->PERSON_NAME 385, PHONE->PERSON_NAME 317, GOVERNMENT_ID->PERSON_NAME 257, FINANCIAL->PERSON_NAME 257, CREDENTIAL->PERSON_NAME 213, ADDRESS->PERSON_NAME 183, DATE_OF_BIRTH->PERSON_NAME 180

threshold sweep on this split (* = best within budget here; ^ = threshold used)
        t  R mac  R mic  sa FPR  spill   prec   safe
    0.010  100.0  100.0  58.40%  1.52%   13.2  100.0
    0.050   99.9   99.9  33.23%  1.24%   20.6   99.8
    0.090   99.8   99.9  17.15%  1.02%   32.8   99.8
    0.130   99.6   99.9  11.11%  0.92%   42.7   99.3
    0.170   99.5   99.9   7.39%  0.86%   52.6   98.8
    0.210   99.4   99.8   4.94%  0.82%   62.3   98.1
    0.250   99.4   99.8   3.24%  0.78%   71.5   98.1
    0.290   99.2   99.8   2.39%  0.76%   77.2   97.3
    0.330   99.0   99.7   1.89%  0.76%   81.0   96.9
    0.370   99.0   99.7   1.53%  0.75%   84.0   96.8
    0.390   98.9   99.7   1.40%  0.74%   85.2   96.3
    0.400   98.7   99.6   1.35%  0.74%   85.7   95.9
    0.410   98.5   99.6   1.29%  0.74%   86.2   95.4
    0.430   98.5   99.6   1.18%  0.74%   87.2   95.2
    0.450   98.4   99.6   1.09%  0.74%   88.0   95.1
    0.470   98.1   99.5   1.02%  0.73%   88.7   94.4
*^  0.480   98.1   99.5   0.97%  0.73%   89.1   94.2
    0.500   98.0   99.5   0.91%  0.73%   89.8   93.9
    0.510   97.8   99.4   0.87%  0.72%   90.2   93.5
    0.520   97.6   99.4   0.84%  0.72%   90.5   92.8
    0.540   97.1   99.3   0.79%  0.72%   91.0   91.7
    0.550   96.6   99.2   0.75%  0.72%   91.4   90.8
    0.560   96.4   99.2   0.72%  0.72%   91.7   90.1
    0.580   96.4   99.1   0.66%  0.72%   92.3   89.9
    0.590   96.3   99.1   0.62%  0.71%   92.8   89.6
    0.600   95.8   99.0   0.60%  0.71%   93.0   88.9
    0.610   95.7   99.0   0.57%  0.71%   93.3   88.8
    0.620   95.1   98.8   0.55%  0.71%   93.5   87.4
    0.640   94.6   98.7   0.50%  0.70%   94.0   86.4
    0.650   94.2   98.5   0.48%  0.70%   94.3   85.0
    0.660   93.9   98.4   0.46%  0.69%   94.5   83.5
    0.680   93.2   98.2   0.43%  0.69%   94.9   81.8
    0.700   92.2   97.9   0.40%  0.68%   95.1   78.7
    0.710   91.7   97.8   0.38%  0.68%   95.3   77.5
    0.720   91.4   97.7   0.37%  0.68%   95.5   76.1
    0.730   90.6   97.5   0.35%  0.67%   95.7   73.9
    0.740   90.5   97.3   0.34%  0.67%   95.9   72.9
    0.760   89.8   97.0   0.31%  0.66%   96.1   69.8
    0.770   88.9   96.4   0.29%  0.66%   96.3   65.2
    0.780   88.3   96.1   0.29%  0.65%   96.4   62.2
    0.790   87.3   95.6   0.28%  0.65%   96.5   58.3
    0.800   86.8   95.1   0.26%  0.64%   96.7   54.5
    0.810   86.2   94.5   0.25%  0.63%   96.8   50.3
    0.820   85.5   93.9   0.23%  0.61%   97.0   46.7
    0.830   84.4   93.0   0.22%  0.60%   97.1   42.2
    0.840   83.6   92.1   0.20%  0.59%   97.3   38.8
    0.850   83.0   90.8   0.19%  0.56%   97.5   33.7
    0.860   82.1   89.4   0.18%  0.54%   97.6   28.4
    0.870   80.6   87.3   0.16%  0.52%   97.8   22.3
    0.880   79.8   85.2   0.15%  0.50%   97.9   18.9
    0.890   78.7   83.2   0.13%  0.47%   98.1   15.3
    0.900   77.5   80.0   0.12%  0.45%   98.2   12.4
    0.910   75.9   75.6   0.11%  0.41%   98.3   10.1
    0.920   73.7   70.5   0.09%  0.37%   98.4    6.1
    0.930   71.2   64.5   0.08%  0.31%   98.5    4.1
    0.940   67.2   56.4   0.07%  0.26%   98.6    3.4
    0.950   62.4   45.7   0.05%  0.19%   98.7    2.4
    0.960   54.9   32.7   0.03%  0.11%   99.0    2.2
    0.970   45.2   20.2   0.01%  0.06%   99.3    1.2
    0.980   29.1    8.5   0.00%  0.01%   99.4    0.3
    0.990    5.9    1.5   0.00%  0.00%   99.7    0.0

calibration (share of predicted spans touching gold PII, by score): 0.0–0.1 0.0% (n=119568)  0.1–0.2 0.3% (n=21436)  0.2–0.3 1.4% (n=6316)  0.3–0.4 6.1% (n=2127)  0.4–0.5 9.8% (n=1232)  0.5–0.6 15.1% (n=1004)  0.6–0.7 32.5% (n=742)  0.7–0.8 60.0% (n=881)  0.8–0.9 87.4% (n=2910)  0.9–1.0 98.7% (n=15545)
candidate ranking (every predicted span; positive = touches gold PII; 19221 pos / 152540 neg): ROC AUC  99.8 [99.7–99.8]   average precision  98.1 [97.7–98.5]
```
