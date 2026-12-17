# pii-tracer — dev

- pipeline: `pipelines/pii_tracer`, regex: `v1_rules`
- config: `{"what": "Regex + PII-Tracer + learned scorer: gradient-boosted trees (scikit-learn HistGradientBoostingClassifier) over ~155 columns per token (PII-Tracer scores, regex hits, same value elsewhere, word shape, cue words, placeholder signs, place in the ticket, comment headers, timestamp next to a date) give P(token is PII); a second small model gives the type. One cutoff on the probability. No login matching."}`
- note: Regex + PII-Tracer + learned scorer (train.py). Dev: cross-fitted probabilities, each ticket scored by a model that never saw it; evaluate.py picks the cutoff on these same dev tickets, so the dev numbers are slightly optimistic. Test: the final model, trained on all dev tickets.
- note: See README.md (Caveats): cue words and header patterns favour this synthetic dataset; take its lead as an upper bound.
- tickets with a line: 732 of 732 (a ticket without a line counts as nothing redacted)

```
=== pii-tracer  |  split dev: 732 tickets  |  threshold 0.0179 (chosen on dev (best macro recall within 1% loss))  |  failed 0, missing 0, invalid spans 0

recall macro  99.1 [98.6–99.5]   micro  99.4 [99.2–99.6]   relaxed macro (≥50% hidden)  99.3 [98.8–99.7]
standalone FPR   1.0 [0.9–1.1] (within the 1% budget)
safe tickets (PII tickets with no leak) 546/587 =  93.0 [91.0–94.9]   clean tickets with any redaction 84/145   redaction precision  88.4 [87.4–89.5]
non-PII tokens 404,579; redacted: spill 1,100 (0.3%, free), standalone decoy 1,897, standalone other 2,137
partial AUC (mean recall-within-budget over budgets 0–2%):  97.6 [97.0–98.2]  (threshold grid: the exact value is at most 0.18 points higher)
relaxed partial AUC (mean relaxed macro recall within budget over budgets 0–1%):  96.8 [96.0–97.5]

by gold type      items     recall [95% CI] strict  >=50%  chars values tickets
PERSON_NAME        8235    99.6 [99.4–99.8]   99.6   99.6   99.8   99.6    96.7
INFRASTRUCTURE     1417    98.3 [96.7–99.5]   98.3   98.6   99.2   97.5    97.6
EMAIL               387   99.7 [99.1–100.0]   99.7  100.0   99.9   99.6    99.5
ORGANISATION_ID     427    98.8 [97.4–99.8]   98.6   98.8   98.9   97.4    96.6
ONLINE_ID           491    99.2 [98.4–99.8]   99.2   99.4   99.3   98.3    97.7
PHONE               317 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
FINANCIAL           257 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
GOVERNMENT_ID       257 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
CREDENTIAL          213 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
ADDRESS             183   99.5 [98.1–100.0]   99.5  100.0   99.9   99.1    98.9
DATE_OF_BIRTH       181    95.0 [89.8–99.0]   95.0   96.1   96.2   94.0    95.0
  recall: <= min(2, n/4) letters/digits left visible | strict: none visible | chars: share of letters/digits redacted
  values: every mention of the value protected | tickets: every item of this type in the ticket protected

by predicted type  spans touch PII token prec standalone tok share of loss
PERSON_NAME        15567      94.2       95.1            802          19.9
INFRASTRUCTURE      6162      88.8       91.5            668          16.6
ONLINE_ID           2188      61.6       62.3            865          21.4
EMAIL               1756      88.3       90.3            183           4.5
ORGANISATION_ID     1584      45.8       46.7            889          22.0
ADDRESS             1363      95.8       95.8             58           1.4
PHONE                900      93.1       93.5             63           1.6
DATE_OF_BIRTH        839      65.1       66.3            289           7.2
CREDENTIAL           666      86.2       89.8             76           1.9
FINANCIAL            615      87.6       90.7             77           1.9
GOVERNMENT_ID        493      65.9       64.9            180           4.5
  touch PII: spans overlapping any gold item | token prec: redacted tokens that are PII or spill

by source (top 15 by loss)  spans touch PII token prec standalone tok
stack:ORGANISATION_ID        1584      45.8       46.7            889
stack:ONLINE_ID              2188      61.6       62.3            865
stack:PERSON_NAME           15567      94.2       95.1            802
stack:INFRASTRUCTURE         6162      88.8       91.5            668
stack:DATE_OF_BIRTH           839      65.1       66.3            289
stack:EMAIL                  1756      88.3       90.3            183
stack:GOVERNMENT_ID           493      65.9       64.9            180
stack:FINANCIAL               615      87.6       90.7             77
stack:CREDENTIAL              666      86.2       89.8             76
stack:PHONE                   900      93.1       93.5             63
stack:ADDRESS                1363      95.8       95.8             58

slice hard: - 99.6% (n=11647)   test_data 99.1% (n=225)   url 100.0% (n=192)   identifier 89.5% (n=191)   path 100.0% (n=110)   url, personal part only 100.0% (n=96)

slice origin: cast 99.9% (n=5684)   model 99.2% (n=3812)   planned 98.7% (n=2869)

slice kind: identifier_name 90.2% (n=205)   edrpou 100.0% (n=185)   path_login 100.0% (n=170)   hostname 100.0% (n=159)   phone 100.0% (n=152)   dob 95.2% (n=146)   address 99.3% (n=135)   email_work 100.0% (n=101)   iban 100.0% (n=96)   url_user_id 100.0% (n=96)   card 100.0% (n=88)   public_ip 100.0% (n=83)   client_id 97.5% (n=81)   private_ip 100.0% (n=81)   email_personal 100.0% (n=80)   rnokpp 100.0% (n=77)   contract 97.4% (n=76)   url_uuid 100.0% (n=57)   user_id 100.0% (n=51)   end_user_ip 100.0% (n=44)   test_data_phone 100.0% (n=39)   url_email 100.0% (n=38)   id_card 100.0% (n=37)   conn_string 100.0% (n=35)   test_data_dob 97.0% (n=33)   unzr 0 of 25 missed   foreign_passport 0 of 23 missed   handle 1 of 23 missed   test_data_address 0 of 23 missed   url_login 0 of 23 missed   driver_licence 0 of 22 missed   gitlab_token 0 of 21 missed   passport_book 0 of 21 missed   test_data_email_work 0 of 21 missed   test_data_user_id 0 of 20 missed   telegram_token 0 of 18 missed   advertising_id 0 of 17 missed   github_token 0 of 17 missed   test_data_rnokpp 0 of 17 missed   customer_uuid 0 of 16 missed   aws_key 0 of 15 missed   google_api_key 0 of 15 missed   push_token 0 of 15 missed   ipv6 1 of 14 missed   jwt 0 of 14 missed   test_data_card 0 of 13 missed   test_data_iban 0 of 13 missed   password_config 0 of 12 missed   password_prose 0 of 12 missed   test_data_end_user_ip 0 of 12 missed   slack_webhook 0 of 11 missed   bearer 0 of 10 missed   imei 1 of 10 missed   test_data_driver_licence 0 of 10 missed   stripe_key 0 of 9 missed   test_data_email_personal 0 of 9 missed   test_data_unzr 0 of 9 missed   mac 0 of 8 missed   test_data_imei 1 of 3 missed   test_data_foreign_passport 0 of 2 missed   test_data_passport_book 0 of 1 missed

slice language: uk+en 99.4% (n=7469)   uk 99.3% (n=1735)   uk+ru/surzhyk 99.5% (n=805)   ru+en 99.7% (n=620)   en+uk 99.3% (n=604)   en 99.1% (n=588)   uk+ru-quote 99.6% (n=544)

slice generator: gemini 99.6% (n=11229)   claude 97.4% (n=1136)

decoys destroyed (a standalone token redacted; +s = only spill, free), by kind:
unplanned/adjudicated 78/863 +8s   order 88/292 +5s   invoice 89/194 +1s   example_email 18/138   doc_placeholder 40/137 +1s   phone_mask 6/135   role_email 25/129   order_no 63/126 +1s   datacenter 0/125   np_branch 3/119   masked_card 41/109 +7s   other_date 24/105   hotline 27/97   version 8/96   company_founded 1/93   test_user 20/91   txn_id 32/89 +2s   iban_placeholder 9/86   request_id 79/84   unplanned/llm 2/81   service_account 18/78   test_card 19/78   unix_ts 14/76   product 4/75   broadcast_mac 12/65   ussd 1/65   commit_sha 5/64   company_bot 41/64   trace_id 2/61   emulator_imei 30/60   sample_name 45/55 +1s   public_site 42/54   public_dns 3/50   doc_ip 27/49   loopback 7/48   aws_example 11/47   cdn_ip 46/46   placeholder 7/46   env_ref 1/35 +1s   famous 6/34   common_noun 0/16   unplanned/review_fix 3/3

type confusion (gold -> predicted, top 10): ONLINE_ID->INFRASTRUCTURE 48, ONLINE_ID->ORGANISATION_ID 41, INFRASTRUCTURE->ONLINE_ID 34, GOVERNMENT_ID->PERSON_NAME 11, CREDENTIAL->INFRASTRUCTURE 11, ORGANISATION_ID->ONLINE_ID 11, ORGANISATION_ID->EMAIL 9, PERSON_NAME->ONLINE_ID 7, EMAIL->INFRASTRUCTURE 7, PERSON_NAME->FINANCIAL 4

threshold sweep on this split (* = best within budget here; ^ = threshold used)
        t  R mac  R mic  sa FPR  spill   prec   safe
    0.002   99.6   99.8   3.33%  0.67%   70.7   97.3
    0.004   99.4   99.6   2.13%  0.53%   78.7   95.9
    0.005   99.4   99.6   1.87%  0.49%   80.7   95.4
    0.006   99.3   99.6   1.68%  0.45%   82.3   94.9
    0.009   99.3   99.6   1.42%  0.40%   84.5   94.7
    0.011   99.2   99.5   1.26%  0.36%   85.9   94.4
    0.015   99.2   99.5   1.07%  0.30%   87.7   93.5
    0.018   99.1   99.4   1.00%  0.27%   88.3   93.0
    0.018   99.1   99.4   1.00%  0.27%   88.4   93.0
*^  0.018   99.1   99.4   1.00%  0.27%   88.4   93.0
    0.018   99.1   99.4   0.99%  0.27%   88.4   93.0
    0.018   99.1   99.4   0.99%  0.27%   88.5   93.0
    0.019   99.1   99.4   0.97%  0.27%   88.7   92.8
    0.020   99.0   99.4   0.94%  0.26%   89.0   92.8
    0.024   98.9   99.3   0.84%  0.23%   90.0   92.5
    0.027   98.9   99.3   0.79%  0.22%   90.5   92.2
    0.029   98.7   99.2   0.76%  0.20%   90.8   91.7
    0.033   98.6   99.1   0.70%  0.18%   91.5   91.5
    0.038   98.5   99.0   0.64%  0.17%   92.1   90.8
    0.042   98.3   98.9   0.60%  0.15%   92.5   90.1
    0.047   98.1   98.8   0.57%  0.14%   92.9   89.4
    0.056   97.9   98.7   0.52%  0.12%   93.5   88.8
    0.066   97.7   98.6   0.48%  0.10%   93.9   87.9
    0.075   97.6   98.6   0.44%  0.09%   94.4   87.6
    0.086   97.4   98.5   0.40%  0.08%   94.8   86.9
    0.098   97.3   98.5   0.37%  0.07%   95.2   86.7
    0.111   97.1   98.4   0.34%  0.06%   95.5   86.0
    0.127   96.9   98.3   0.33%  0.05%   95.8   85.0
    0.144   96.7   98.2   0.31%  0.05%   96.0   84.3
    0.162   96.4   98.1   0.28%  0.04%   96.3   83.3
    0.182   96.2   98.0   0.26%  0.04%   96.5   82.6
    0.203   96.0   97.9   0.24%  0.03%   96.8   81.6
    0.226   95.6   97.7   0.23%  0.03%   97.0   80.1
    0.253   95.3   97.6   0.21%  0.03%   97.2   78.7
    0.282   94.9   97.4   0.19%  0.03%   97.4   76.8
    0.317   94.6   97.3   0.18%  0.02%   97.6   75.1
    0.352   94.1   97.0   0.17%  0.02%   97.7   73.8
    0.387   93.7   96.8   0.16%  0.02%   97.9   72.9
    0.420   93.3   96.6   0.14%  0.01%   98.0   71.9
    0.463   92.9   96.4   0.13%  0.01%   98.2   70.5
    0.503   92.6   96.3   0.12%  0.01%   98.3   69.0
    0.540   92.2   96.1   0.11%  0.01%   98.5   67.0
    0.582   91.8   95.8   0.10%  0.01%   98.6   65.2
    0.620   91.2   95.6   0.09%  0.01%   98.8   63.2
    0.653   90.7   95.4   0.08%  0.01%   98.9   61.2
    0.695   90.2   95.2   0.07%  0.01%   99.0   60.0
    0.736   89.6   95.0   0.06%  0.01%   99.1   58.4
    0.766   89.1   94.7   0.06%  0.01%   99.2   56.9
    0.791   88.3   94.3   0.05%  0.00%   99.3   54.7
    0.818   87.7   94.0   0.05%  0.00%   99.4   52.6
    0.841   87.2   93.7   0.04%  0.00%   99.4   50.8
    0.862   86.3   93.2   0.04%  0.00%   99.5   48.0
    0.896   84.9   92.5   0.03%  0.00%   99.6   44.1
    0.922   83.0   91.4   0.02%  0.00%   99.7   37.5
    0.945   80.7   89.9   0.02%  0.00%   99.7   31.7
    0.955   79.0   88.9   0.01%  0.00%   99.8   27.9
    0.964   76.9   87.6   0.01%  0.00%   99.8   24.2
    0.973   74.0   86.0   0.01%  0.00%   99.8   21.0
    0.982   69.5   83.4   0.01%  0.00%   99.9   17.0
    0.986   65.6   81.1   0.00%  0.00%   99.9   11.6
    0.991   60.0   77.3   0.00%  0.00%  100.0    6.6
    0.995   48.3   69.2   0.00%  0.00%  100.0    2.7
    0.998   34.6   56.2   0.00%  0.00%  100.0    1.2
    0.999   22.2   40.3   0.00%  0.00%  100.0    0.5
    1.000    0.2    0.2   0.00%  0.00%  100.0    0.0

calibration (share of predicted spans touching gold PII, by score): 0.0–0.1 14.5% (n=14557)  0.1–0.2 34.1% (n=759)  0.2–0.3 38.2% (n=411)  0.3–0.4 50.3% (n=320)  0.4–0.5 53.6% (n=250)  0.5–0.6 56.2% (n=258)  0.6–0.7 65.5% (n=278)  0.7–0.8 75.3% (n=336)  0.8–0.9 85.0% (n=593)  0.9–1.0 99.5% (n=25354)
candidate ranking (every predicted span; positive = touches gold PII; 29141 pos / 13975 neg): ROC AUC  96.7 [96.3–97.0]   average precision  98.6 [98.4–98.8]
```
