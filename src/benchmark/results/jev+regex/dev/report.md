# jev+regex — dev

- pipeline: `pipelines/jev/final_regex`, regex: `v1_rules`
- config: `{"model": "jev-1.14.0", "code_sha": "550f00042ee1", "variant": "V0S", "design_code_sha": "5f6e2cca5bf6", "design": {"kind": "word", "definition": "policy", "window": "value", "target": "marker", "phrasing": "part", "criteria": false, "language": "en", "pieces": false, "salt": "", "policy": "v2", "wording": "short"}, "config_sha": "765ee1e4b4ac", "skip_list": "skip_words.txt", "skip_sha": "d8504fc0f28d", "jev_min_score": 0.01, "jev_type": "type of an overlapping regex hit, else PERSON_NAME", "cost": "real tokens when asked; cached answers: character estimate x 0.752", "base_attempt": "final", "regex_kept": "hard hits only (score 1.0)", "final_sha": "0ab420a2fc44"}`
- note: Jev + regex, run "jev+regex" (a control, not the chosen system): the Jev spans of final/ unchanged, plus the regex hard hits (score 1.0); soft hits dropped. Jev spans take the type of a regex hit they overlap, else PERSON_NAME. Same answers and cache as final/, so on tickets it has run this asks nothing. cost_usd as final/'s (regex costs ~4 ms of CPU).
- tickets with a line: 732 of 732 (a ticket without a line counts as nothing redacted)

```
=== jev+regex  |  split dev: 732 tickets  |  threshold 0.49 (chosen on dev (best macro recall within 1% loss))  |  failed 0, missing 0, invalid spans 0
cost/ticket $0.00036   latency/ticket 0.01s

recall macro  98.2 [97.3–98.9]   micro  99.6 [99.3–99.8]   relaxed macro (≥50% hidden)  99.6 [99.0–99.9]
standalone FPR   1.0 [0.9–1.1] (within the 1% budget)
safe tickets (PII tickets with no leak) 558/587 =  95.1 [93.2–96.6]   clean tickets with any redaction 93/145   redaction precision  89.1 [88.2–90.1]
non-PII tokens 404,579; redacted: spill 3,036 (0.8%, free), standalone decoy 1,883, standalone other 2,112
partial AUC (mean recall-within-budget over budgets 0–2%):  92.0 [90.6–93.2]  (threshold grid: the exact value is at most 0.09 points higher)
relaxed partial AUC (mean relaxed macro recall within budget over budgets 0–1%):  89.3 [87.0–91.5]

by gold type      items     recall [95% CI] strict  >=50%  chars values tickets
PERSON_NAME        8235 100.0 [100.0–100.0]   99.0  100.0   99.9  100.0    99.8
INFRASTRUCTURE     1417    99.7 [99.4–99.9]   99.7   99.7   99.8   99.2    98.9
EMAIL               387 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
ORGANISATION_ID     427   96.5 [90.5–100.0]   96.5   96.5   96.7   95.4    97.5
ONLINE_ID           491 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
PHONE               317   99.4 [98.4–100.0]   97.8  100.0   99.6   99.0    98.9
FINANCIAL           257 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
GOVERNMENT_ID       257   96.5 [91.4–100.0]   96.5  100.0   98.9   97.7    97.3
CREDENTIAL          213 100.0 [100.0–100.0]  100.0  100.0  100.0  100.0   100.0
ADDRESS             183    89.6 [84.2–94.1]   75.4  100.0   97.7   85.8    83.0
DATE_OF_BIRTH       181   98.9 [96.2–100.0]   80.1   98.9   96.9   98.3    99.0
  recall: <= min(2, n/4) letters/digits left visible | strict: none visible | chars: share of letters/digits redacted
  values: every mention of the value protected | tickets: every item of this type in the ticket protected

by predicted type  spans touch PII token prec standalone tok share of loss
PERSON_NAME        21020      88.7       88.2           3820          95.6
FINANCIAL            898      97.6       97.4             19           0.5
EMAIL                773      96.4       94.0            100           2.5
PHONE                524      99.2       99.5              2           0.1
GOVERNMENT_ID        417      87.1       82.8             52           1.3
ORGANISATION_ID      350     100.0      100.0              0           0.0
CREDENTIAL           316      99.7      100.0              0           0.0
DATE_OF_BIRTH        108      92.6       99.2              2           0.1
  touch PII: spans overlapping any gold item | token prec: redacted tokens that are PII or spill

by source (top 15 by loss)  spans touch PII token prec standalone tok
jev                         21187      88.8       89.4           3819
regex:email                   399      93.7       93.8            100
regex:ua_name_patronymic      652      96.6       96.6             44
regex:rnokpp                  135      72.6       72.6             37
regex:payment_card            108      90.7       95.0             16
regex:ua_document_series       36      58.3       65.9             15
regex:ua_phone_intl           182      98.9       99.5              2
regex:iban                    143      98.6       99.5              2
regex:date_of_birth            50     100.0       99.2              2
regex:jira_mention           1014     100.0      100.0              0
regex:edrpou                  177     100.0      100.0              0
regex:ua_surname_initials     105     100.0      100.0              0
regex:ua_unzr                  34     100.0      100.0              0
regex:ua_id_card               25     100.0      100.0              0
regex:gitlab_token             20     100.0      100.0              0

slice hard: - 99.6% (n=11647)   test_data 98.7% (n=225)   url 99.5% (n=192)   identifier 100.0% (n=191)   path 100.0% (n=110)   url, personal part only 100.0% (n=96)

slice origin: cast 100.0% (n=5684)   model 99.5% (n=3812)   planned 98.8% (n=2869)

slice kind: identifier_name 100.0% (n=205)   edrpou 100.0% (n=185)   path_login 100.0% (n=170)   hostname 100.0% (n=159)   phone 98.7% (n=152)   dob 99.3% (n=146)   address 88.9% (n=135)   email_work 100.0% (n=101)   iban 100.0% (n=96)   url_user_id 99.0% (n=96)   card 100.0% (n=88)   public_ip 98.8% (n=83)   client_id 100.0% (n=81)   private_ip 100.0% (n=81)   email_personal 100.0% (n=80)   rnokpp 100.0% (n=77)   contract 98.7% (n=76)   url_uuid 100.0% (n=57)   user_id 100.0% (n=51)   end_user_ip 100.0% (n=44)   test_data_phone 100.0% (n=39)   url_email 100.0% (n=38)   id_card 100.0% (n=37)   conn_string 100.0% (n=35)   test_data_dob 100.0% (n=33)   unzr 0 of 25 missed   foreign_passport 0 of 23 missed   handle 0 of 23 missed   test_data_address 3 of 23 missed   url_login 0 of 23 missed   driver_licence 9 of 22 missed   gitlab_token 0 of 21 missed   passport_book 0 of 21 missed   test_data_email_work 0 of 21 missed   test_data_user_id 0 of 20 missed   telegram_token 0 of 18 missed   advertising_id 0 of 17 missed   github_token 0 of 17 missed   test_data_rnokpp 0 of 17 missed   customer_uuid 0 of 16 missed   aws_key 0 of 15 missed   google_api_key 0 of 15 missed   push_token 0 of 15 missed   ipv6 0 of 14 missed   jwt 0 of 14 missed   test_data_card 0 of 13 missed   test_data_iban 0 of 13 missed   password_config 0 of 12 missed   password_prose 0 of 12 missed   test_data_end_user_ip 0 of 12 missed   slack_webhook 0 of 11 missed   bearer 0 of 10 missed   imei 0 of 10 missed   test_data_driver_licence 0 of 10 missed   stripe_key 0 of 9 missed   test_data_email_personal 0 of 9 missed   test_data_unzr 0 of 9 missed   mac 0 of 8 missed   test_data_imei 0 of 3 missed   test_data_foreign_passport 0 of 2 missed   test_data_passport_book 0 of 1 missed

slice language: uk+en 99.7% (n=7469)   uk 99.0% (n=1735)   uk+ru/surzhyk 100.0% (n=805)   ru+en 98.7% (n=620)   en+uk 99.8% (n=604)   en 99.8% (n=588)   uk+ru-quote 100.0% (n=544)

slice generator: gemini 99.7% (n=11229)   claude 98.3% (n=1136)

decoys destroyed (a standalone token redacted; +s = only spill, free), by kind:
unplanned/adjudicated 49/863 +1s   order 9/292   invoice 25/194 +2s   example_email 2/138   doc_placeholder 57/137   phone_mask 51/135   role_email 21/129   order_no 13/126   datacenter 2/125   np_branch 14/119   masked_card 101/109   other_date 1/105   hotline 49/97   version 2/96   company_founded 0/93   test_user 32/91   txn_id 6/89   iban_placeholder 42/86   request_id 0/84   unplanned/llm 9/81   service_account 1/78   test_card 32/78   unix_ts 0/76   product 0/75   broadcast_mac 65/65   ussd 0/65   commit_sha 0/64   company_bot 0/64   trace_id 0/61   emulator_imei 60/60   sample_name 47/55   public_site 11/54   public_dns 1/50   doc_ip 0/49   loopback 9/48   aws_example 1/47   cdn_ip 5/46   placeholder 22/46   env_ref 3/35   famous 11/34   common_noun 0/16   unplanned/review_fix 3/3

type confusion (gold -> predicted, top 10): INFRASTRUCTURE->PERSON_NAME 1393, ONLINE_ID->PERSON_NAME 491, ORGANISATION_ID->PERSON_NAME 235, ADDRESS->PERSON_NAME 183, PHONE->PERSON_NAME 137, DATE_OF_BIRTH->PERSON_NAME 130, GOVERNMENT_ID->PERSON_NAME 79, CREDENTIAL->PERSON_NAME 61, EMAIL->PERSON_NAME 19, FINANCIAL->PERSON_NAME 18

threshold sweep on this split (* = best within budget here; ^ = threshold used)
        t  R mac  R mic  sa FPR  spill   prec   safe
    0.010  100.0  100.0  58.23%  1.70%   13.5  100.0
    0.050   99.9   99.9  33.08%  1.41%   21.0   99.8
    0.090   99.8   99.9  17.04%  1.15%   33.3   99.8
    0.130   99.6   99.9  11.08%  0.98%   43.0   99.3
    0.170   99.5   99.9   7.40%  0.89%   52.7   98.8
    0.210   99.4   99.8   4.96%  0.84%   62.3   98.5
    0.250   99.4   99.8   3.26%  0.80%   71.4   98.5
    0.290   99.2   99.8   2.42%  0.79%   77.1   97.8
    0.320   99.1   99.8   2.03%  0.78%   80.0   97.4
    0.340   99.1   99.8   1.80%  0.78%   81.9   97.4
    0.380   99.0   99.7   1.50%  0.77%   84.3   97.1
    0.390   99.0   99.7   1.44%  0.77%   84.9   96.9
    0.400   98.8   99.7   1.38%  0.77%   85.4   96.6
    0.420   98.7   99.7   1.27%  0.76%   86.4   96.3
    0.440   98.5   99.6   1.16%  0.76%   87.5   95.9
    0.460   98.4   99.6   1.08%  0.76%   88.2   95.7
    0.480   98.3   99.6   1.02%  0.75%   88.8   95.1
*^  0.490   98.2   99.6   0.99%  0.75%   89.1   95.1
    0.500   98.2   99.6   0.95%  0.75%   89.5   94.9
    0.510   98.0   99.5   0.91%  0.75%   89.8   94.5
    0.520   97.8   99.5   0.88%  0.75%   90.1   93.9
    0.540   97.3   99.4   0.83%  0.74%   90.6   92.7
    0.550   96.8   99.3   0.79%  0.74%   91.0   91.8
    0.560   96.6   99.3   0.77%  0.74%   91.3   91.3
    0.580   96.6   99.2   0.70%  0.74%   91.9   91.3
    0.590   96.5   99.2   0.66%  0.74%   92.4   91.0
    0.600   95.9   99.1   0.64%  0.74%   92.6   90.3
    0.610   95.9   99.1   0.61%  0.74%   92.9   90.1
    0.620   95.3   99.0   0.59%  0.73%   93.1   89.1
    0.640   94.8   98.8   0.55%  0.73%   93.6   87.9
    0.650   94.4   98.7   0.52%  0.72%   93.8   86.7
    0.670   94.1   98.6   0.50%  0.72%   94.1   85.9
    0.680   93.5   98.5   0.47%  0.71%   94.4   85.0
    0.690   93.1   98.4   0.46%  0.71%   94.5   84.2
    0.700   92.7   98.2   0.45%  0.70%   94.6   82.6
    0.710   92.1   98.1   0.43%  0.70%   94.8   81.6
    0.720   91.9   98.1   0.42%  0.70%   95.0   80.9
    0.730   91.2   97.9   0.39%  0.69%   95.2   79.2
    0.750   90.7   97.7   0.37%  0.69%   95.5   77.3
    0.770   89.6   97.2   0.34%  0.68%   95.8   73.6
    0.790   88.1   96.7   0.33%  0.68%   95.9   68.8
    0.800   87.7   96.4   0.31%  0.67%   96.1   65.4
    0.810   87.2   95.9   0.30%  0.65%   96.3   62.0
    0.820   86.6   95.5   0.28%  0.64%   96.4   59.6
    0.830   85.6   94.9   0.27%  0.62%   96.5   55.9
    0.840   85.0   94.3   0.26%  0.61%   96.7   52.6
    0.850   84.5   93.3   0.24%  0.59%   96.9   48.6
    0.860   83.8   92.4   0.23%  0.56%   97.0   43.4
    0.870   82.6   90.9   0.21%  0.54%   97.2   37.0
    0.880   82.2   89.4   0.20%  0.52%   97.3   32.4
    0.890   81.6   88.0   0.19%  0.49%   97.4   27.9
    0.900   80.9   85.7   0.17%  0.48%   97.6   22.3
    0.910   79.6   81.9   0.16%  0.44%   97.7   17.0
    0.920   77.9   77.7   0.15%  0.39%   97.8   11.9
    0.930   76.0   73.0   0.13%  0.34%   97.8    9.0
    0.940   73.7   66.1   0.12%  0.28%   97.9    5.6
    0.950   70.2   56.9   0.10%  0.22%   97.9    3.4
    0.960   65.2   44.9   0.08%  0.15%   98.0    2.7
    0.970   59.5   33.5   0.07%  0.10%   97.9    2.6
    0.980   51.7   23.6   0.06%  0.05%   97.3    2.0
    0.990   44.0   20.5   0.05%  0.04%   97.0    1.9
    1.000   42.7   20.1   0.05%  0.04%   97.0    1.9

calibration (share of predicted spans touching gold PII, by score): 0.0–0.1 0.0% (n=119568)  0.1–0.2 0.3% (n=21436)  0.2–0.3 1.4% (n=6316)  0.3–0.4 6.1% (n=2127)  0.4–0.5 9.8% (n=1232)  0.5–0.6 15.1% (n=1004)  0.6–0.7 32.5% (n=742)  0.7–0.8 60.0% (n=881)  0.8–0.9 87.4% (n=2910)  0.9–1.0 98.3% (n=18764)
candidate ranking (every predicted span; positive = touches gold PII; 22327 pos / 152653 neg): ROC AUC  99.7 [99.7–99.8]   average precision  97.4 [96.9–97.8]
```
