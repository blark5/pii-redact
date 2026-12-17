# pii-tracer — test

- pipeline: `pipelines/pii_tracer`, regex: `v1_rules`
- config: `{"what": "Regex + PII-Tracer + learned scorer: gradient-boosted trees (scikit-learn HistGradientBoostingClassifier) over ~155 columns per token (PII-Tracer scores, regex hits, same value elsewhere, word shape, cue words, placeholder signs, place in the ticket, comment headers, timestamp next to a date) give P(token is PII); a second small model gives the type. One cutoff on the probability. No login matching."}`
- note: Regex + PII-Tracer + learned scorer (train.py). Dev: cross-fitted probabilities, each ticket scored by a model that never saw it; evaluate.py picks the cutoff on these same dev tickets, so the dev numbers are slightly optimistic. Test: the final model, trained on all dev tickets.
- note: See README.md (Caveats): cue words and header patterns favour this synthetic dataset; take its lead as an upper bound.
- tickets with a line: 1705 of 1705 (a ticket without a line counts as nothing redacted)

```
=== pii-tracer  |  split test: 1705 tickets  |  threshold 0.0179 (from dev (chosen there, applied unchanged))  |  failed 0, missing 0, invalid spans 0
threshold transfer: ok (test macro recall and standalone FPR match dev within sampling noise)

recall macro  98.9 [98.6–99.3]   micro  99.4 [99.3–99.5]   relaxed macro (≥50% hidden)  99.2 [98.9–99.5]
standalone FPR   0.9 [0.9–1.0] (within the 1% budget)
safe tickets (PII tickets with no leak) 1274/1367 =  93.2 [91.8–94.5]   clean tickets with any redaction 215/338   redaction precision  89.1 [88.5–89.7]
non-PII tokens 944,518; redacted: spill 2,953 (0.3%, free), standalone decoy 3,767, standalone other 5,101
partial AUC (mean recall-within-budget over budgets 0–2%):  97.9 [97.6–98.3]  (threshold grid: the exact value is at most 0.18 points higher)
relaxed partial AUC (mean relaxed macro recall within budget over budgets 0–1%):  97.2 [96.7–97.6]

by gold type      items     recall [95% CI] strict  >=50%  chars values tickets
PERSON_NAME       18830    99.7 [99.5–99.8]   99.7   99.7   99.8   99.7    97.4
INFRASTRUCTURE     3429    99.0 [98.6–99.5]   99.0   99.3   99.6   98.0    97.5
EMAIL               947 100.0 [100.0–100.0]   99.9  100.0  100.0  100.0   100.0
ORGANISATION_ID     935    97.2 [95.5–98.6]   97.2   97.8   97.7   95.2    94.2
ONLINE_ID          1043    97.5 [95.8–98.9]   97.5   98.3   99.0   96.0    96.6
PHONE               749 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
FINANCIAL           655   99.7 [99.0–100.0]   99.7   99.7   99.8   99.7    99.6
GOVERNMENT_ID       489   99.6 [98.9–100.0]   99.6   99.8   99.7   99.3    99.2
CREDENTIAL          518 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
ADDRESS             496   99.8 [99.4–100.0]   99.6  100.0   99.9   99.7    99.6
DATE_OF_BIRTH       396    95.7 [93.0–97.9]   95.2   96.5   96.7   94.8    94.6
  recall: <= min(2, n/4) letters/digits left visible | strict: none visible | chars: share of letters/digits redacted
  values: every mention of the value protected | tickets: every item of this type in the ticket protected

by predicted type  spans touch PII token prec standalone tok share of loss
PERSON_NAME        35160      94.3       95.3           1766          19.9
INFRASTRUCTURE     15057      89.5       92.0           1480          16.7
ONLINE_ID           5381      62.9       64.2           2017          22.7
EMAIL               4220      89.1       91.6            389           4.4
ADDRESS             3641      96.6       96.7            123           1.4
ORGANISATION_ID     3425      47.9       48.7           1841          20.8
PHONE               2196      94.9       95.4            108           1.2
DATE_OF_BIRTH       1706      68.6       70.1            529           6.0
CREDENTIAL          1636      88.2       91.0            162           1.8
FINANCIAL           1581      85.0       88.9            246           2.8
GOVERNMENT_ID       1064      60.2       60.2            431           4.9
  touch PII: spans overlapping any gold item | token prec: redacted tokens that are PII or spill

by source (top 15 by loss)  spans touch PII token prec standalone tok
stack:ONLINE_ID              5381      62.9       64.2           2017
stack:ORGANISATION_ID        3425      47.9       48.7           1841
stack:PERSON_NAME           35160      94.3       95.3           1766
stack:INFRASTRUCTURE        15057      89.5       92.0           1480
stack:DATE_OF_BIRTH          1706      68.6       70.1            529
stack:GOVERNMENT_ID          1064      60.2       60.2            431
stack:EMAIL                  4220      89.1       91.6            389
stack:FINANCIAL              1581      85.0       88.9            246
stack:CREDENTIAL             1636      88.2       91.0            162
stack:ADDRESS                3641      96.6       96.7            123
stack:PHONE                  2196      94.9       95.4            108

slice hard: - 99.5% (n=26792)   url 100.0% (n=512)   identifier 91.3% (n=503)   test_data 99.5% (n=425)   url, personal part only 100.0% (n=256)   path 100.0% (n=255)

slice origin: cast 99.9% (n=12575)   model 99.2% (n=9013)   planned 98.7% (n=6899)

slice kind: identifier_name 92.6% (n=592)   path_login 100.0% (n=441)   address 99.8% (n=415)   hostname 100.0% (n=401)   edrpou 100.0% (n=393)   phone 100.0% (n=393)   dob 95.9% (n=365)   email_work 100.0% (n=272)   url_user_id 99.6% (n=259)   iban 100.0% (n=238)   contract 93.0% (n=214)   client_id 98.0% (n=205)   public_ip 100.0% (n=204)   card 100.0% (n=194)   private_ip 100.0% (n=176)   url_uuid 100.0% (n=175)   url_email 100.0% (n=168)   email_personal 100.0% (n=156)   rnokpp 100.0% (n=103)   end_user_ip 100.0% (n=84)   id_card 100.0% (n=79)   test_data_phone 100.0% (n=73)   unzr 100.0% (n=69)   conn_string 100.0% (n=64)   foreign_passport 100.0% (n=64)   ipv6 98.4% (n=62)   driver_licence 98.1% (n=52)   handle 100.0% (n=50)   user_id 100.0% (n=49)   passport_book 100.0% (n=46)   test_data_address 100.0% (n=46)   push_token 100.0% (n=40)   stripe_key 100.0% (n=40)   advertising_id 97.4% (n=38)   test_data_card 100.0% (n=38)   github_token 100.0% (n=37)   gitlab_token 100.0% (n=36)   google_api_key 100.0% (n=36)   telegram_token 100.0% (n=36)   test_data_email_work 100.0% (n=35)   test_data_email_personal 100.0% (n=34)   customer_uuid 2 of 29 missed   imei 0 of 29 missed   test_data_iban 0 of 28 missed   test_data_user_id 0 of 28 missed   bearer 0 of 27 missed   password_prose 0 of 27 missed   test_data_rnokpp 0 of 27 missed   test_data_dob 0 of 25 missed   aws_key 0 of 20 missed   jwt 0 of 20 missed   mac 0 of 20 missed   password_config 0 of 19 missed   slack_webhook 0 of 19 missed   test_data_end_user_ip 0 of 19 missed   test_data_mac 0 of 18 missed   url_login 0 of 18 missed   test_data_id_card 0 of 14 missed   test_data_driver_licence 0 of 8 missed   test_data_handle 0 of 7 missed   test_data_ipv6 0 of 6 missed   test_data_unzr 0 of 5 missed   test_data_passport_book 0 of 4 missed   test_data_customer_uuid 2 of 3 missed   test_data_foreign_passport 0 of 3 missed   test_data_imei 0 of 3 missed   test_data_advertising_id 0 of 1 missed

slice language: uk+en 99.4% (n=17379)   uk 99.1% (n=4061)   uk+ru/surzhyk 99.9% (n=1777)   en+uk 99.8% (n=1379)   uk+ru-quote 99.4% (n=1354)   en 99.7% (n=1296)   ru+en 99.4% (n=1241)

slice generator: gemini 99.6% (n=25789)   claude 97.7% (n=2698)

decoys destroyed (a standalone token redacted; +s = only spill, free), by kind:
unplanned/adjudicated 168/1680 +11s   order 146/615 +7s   invoice 175/493 +4s   datacenter 3/461   order_no 196/431 +9s   example_email 31/363   np_branch 6/336   role_email 67/326 +2s   doc_placeholder 75/321 +2s   txn_id 122/282 +5s   phone_mask 6/265 +1s   other_date 33/225 +1s   company_founded 5/215   hotline 47/197   iban_placeholder 20/178 +3s   version 13/175   test_card 47/174 +4s   ussd 3/170   unplanned/llm 5/169   unix_ts 20/168 +1s   masked_card 92/164 +3s   broadcast_mac 63/151 +1s   service_account 9/150   test_user 28/144 +1s   loopback 21/140   commit_sha 18/134   request_id 124/134   trace_id 1/134   aws_example 21/129   env_ref 0/125   product 1/124   public_dns 6/121   doc_ip 48/119   sample_name 75/115 +1s   placeholder 4/105   emulator_imei 46/101 +4s   public_site 75/96   company_bot 65/92   cdn_ip 86/89   famous 11/63   common_noun 0/55   unplanned/review_fix 3/3

type confusion (gold -> predicted, top 10): INFRASTRUCTURE->ONLINE_ID 109, ONLINE_ID->ORGANISATION_ID 63, ONLINE_ID->INFRASTRUCTURE 49, EMAIL->INFRASTRUCTURE 26, CREDENTIAL->INFRASTRUCTURE 23, ONLINE_ID->PERSON_NAME 21, ORGANISATION_ID->ONLINE_ID 21, PERSON_NAME->EMAIL 13, PERSON_NAME->FINANCIAL 12, PERSON_NAME->INFRASTRUCTURE 11

threshold sweep on this split (^ = threshold used; the best point on test is deliberately not marked)
        t  R mac  R mic  sa FPR  spill   prec   safe
    0.002   99.7   99.8   3.33%  0.68%   70.8   97.3
    0.004   99.6   99.7   2.29%  0.59%   77.6   96.0
    0.005   99.5   99.7   2.01%  0.56%   79.8   95.5
    0.005   99.5   99.7   1.83%  0.54%   81.2   95.2
    0.006   99.4   99.6   1.67%  0.51%   82.5   95.0
    0.007   99.4   99.6   1.56%  0.49%   83.4   94.7
    0.009   99.3   99.6   1.39%  0.45%   84.9   94.5
    0.010   99.3   99.6   1.32%  0.43%   85.5   94.3
    0.010   99.2   99.5   1.27%  0.42%   86.0   94.2
    0.012   99.2   99.5   1.17%  0.39%   86.9   94.1
    0.014   99.1   99.5   1.09%  0.36%   87.7   93.7
    0.015   99.0   99.4   1.02%  0.34%   88.3   93.4
    0.016   99.0   99.4   1.01%  0.34%   88.4   93.4
    0.016   99.0   99.4   1.01%  0.33%   88.4   93.4
    0.016   99.0   99.4   1.00%  0.33%   88.5   93.4
    0.016   99.0   99.4   0.99%  0.33%   88.6   93.3
    0.017   98.9   99.4   0.96%  0.32%   88.8   93.3
    0.019   98.9   99.4   0.91%  0.30%   89.3   93.1
    0.022   98.8   99.4   0.84%  0.27%   90.1   92.8
    0.025   98.7   99.3   0.77%  0.25%   90.8   92.4
    0.029   98.6   99.3   0.72%  0.23%   91.3   92.0
    0.032   98.5   99.2   0.68%  0.21%   91.8   91.7
    0.035   98.4   99.2   0.64%  0.20%   92.2   91.3
    0.042   98.3   99.1   0.58%  0.17%   92.9   90.8
    0.049   98.1   99.0   0.52%  0.15%   93.5   90.1
    0.056   98.0   99.0   0.48%  0.13%   94.0   89.7
    0.062   97.9   99.0   0.44%  0.12%   94.4   88.9
    0.069   97.8   98.9   0.42%  0.11%   94.7   88.4
    0.083   97.6   98.8   0.37%  0.09%   95.2   87.4
    0.097   97.4   98.7   0.33%  0.08%   95.7   86.5
    0.110   97.2   98.7   0.30%  0.07%   96.0   85.8
    0.125   97.0   98.6   0.28%  0.06%   96.4   85.2
    0.142   96.9   98.5   0.26%  0.05%   96.6   84.4
    0.158   96.7   98.4   0.24%  0.04%   96.9   83.2
    0.177   96.5   98.3   0.22%  0.04%   97.1   82.2
    0.195   96.3   98.2   0.20%  0.04%   97.3   80.9
    0.214   96.1   98.2   0.19%  0.03%   97.5   80.2
    0.256   95.7   98.0   0.16%  0.03%   97.8   78.5
    0.279   95.4   97.9   0.15%  0.03%   98.0   77.9
    0.307   95.2   97.7   0.14%  0.02%   98.1   77.0
    0.362   94.6   97.5   0.12%  0.02%   98.4   74.9
    0.423   94.0   97.2   0.10%  0.02%   98.6   72.9
    0.488   93.3   96.9   0.08%  0.01%   98.8   69.9
    0.549   92.8   96.6   0.07%  0.01%   99.0   67.4
    0.614   91.8   96.2   0.06%  0.01%   99.2   64.2
    0.672   90.9   95.8   0.05%  0.01%   99.3   61.0
    0.726   90.1   95.3   0.04%  0.01%   99.4   57.9
    0.776   89.3   94.9   0.04%  0.00%   99.5   55.2
    0.817   88.2   94.3   0.03%  0.00%   99.6   51.3
    0.856   86.8   93.5   0.03%  0.00%   99.6   46.2
    0.889   85.2   92.6   0.02%  0.00%   99.7   41.4
    0.919   83.4   91.6   0.02%  0.00%   99.7   37.3
    0.946   80.2   89.8   0.01%  0.00%   99.8   29.6
    0.960   77.7   88.4   0.01%  0.00%   99.8   25.5
    0.973   73.9   86.1   0.01%  0.00%   99.8   19.8
    0.980   70.5   84.2   0.01%  0.00%   99.9   15.7
    0.987   65.6   81.3   0.01%  0.00%   99.9   11.3
    0.990   61.2   78.6   0.01%  0.00%   99.9    8.4
    0.993   54.3   74.5   0.00%  0.00%   99.9    4.8
    0.995   49.2   70.9   0.00%  0.00%  100.0    3.1
    0.997   41.8   64.7   0.00%  0.00%  100.0    1.8
    0.998   36.0   58.8   0.00%  0.00%  100.0    1.0
    0.998   29.0   50.4   0.00%  0.00%  100.0    0.5
    0.999   17.2   32.6   0.00%  0.00%  100.0    0.1
    1.000    0.1    0.4   0.00%  0.00%  100.0    0.0

calibration (share of predicted spans touching gold PII, by score): 0.0–0.1 14.5% (n=34452)  0.1–0.2 33.2% (n=1854)  0.2–0.3 36.4% (n=901)  0.3–0.4 48.4% (n=616)  0.4–0.5 55.8% (n=563)  0.5–0.6 67.9% (n=577)  0.6–0.7 75.0% (n=604)  0.7–0.8 83.3% (n=771)  0.8–0.9 91.8% (n=1528)  0.9–1.0 99.7% (n=59221)
candidate ranking (every predicted span; positive = touches gold PII; 68467 pos / 32620 neg): ROC AUC  97.0 [96.8–97.1]   average precision  98.7 [98.6–98.8]
```
