# regex — dev

- pipeline: `pipelines/regex_only`, regex: `v1_rules`
- config: `{"scores": {"hard": 1.0, "soft": 0.5}}`
- note: Regex alone, for reference: how much each model adds on top of it.
- tickets with a line: 732 of 732 (a ticket without a line counts as nothing redacted)

```
=== regex  |  split dev: 732 tickets  |  threshold 0.5 (chosen on dev (best macro recall within 1% loss))  |  failed 0, missing 0, invalid spans 0
cost/ticket $nan   latency/ticket 0.00s

recall macro  57.8 [55.9–59.6]   micro  32.1 [31.0–33.3]   relaxed macro (≥50% hidden)  63.6 [61.4–65.6]
standalone FPR   0.2 [0.1–0.2] (within the 1% budget)
safe tickets (PII tickets with no leak) 18/587 =   3.1 [1.7–4.4]   clean tickets with any redaction 29/145   redaction precision  95.3 [94.3–96.2]
non-PII tokens 404,579; redacted: spill 228 (0.1%, free), standalone decoy 683, standalone other 26
partial AUC (mean recall-within-budget over budgets 0–2%):  55.4 [53.3–57.1]
relaxed partial AUC (mean relaxed macro recall within budget over budgets 0–1%):  57.7 [55.4–59.9]

by gold type      items     recall [95% CI] strict  >=50%  chars values tickets
PERSON_NAME        8235    13.6 [13.0–14.2]   13.6   21.3   21.1    5.5     0.0
INFRASTRUCTURE     1417    85.9 [81.3–89.7]   85.9   85.9   82.5   88.8    87.1
EMAIL               387    95.1 [92.2–97.4]   95.1   95.1   94.7   93.2    92.5
ORGANISATION_ID     427    41.5 [32.1–51.4]   41.5   41.5   37.9   39.9    37.8
ONLINE_ID           491    25.3 [18.4–32.0]   25.3   25.3   20.8   25.3    19.4
PHONE               317   99.7 [99.0–100.0]   93.4   99.7   98.9   99.5    99.5
FINANCIAL           257    94.2 [87.2–99.3]   94.2   94.2   92.9   96.3    96.6
GOVERNMENT_ID       257    69.6 [59.7–79.3]   69.6   69.6   72.7   71.9    67.9
CREDENTIAL          213    83.1 [76.8–89.4]   83.1   83.1   88.8   82.3    80.9
ADDRESS             183       0.5 [0.0–1.8]    0.5   56.3   43.2    0.9     0.0
DATE_OF_BIRTH       181    27.6 [20.2–36.4]   27.6   27.6   22.3   33.3    32.7
  recall: <= min(2, n/4) letters/digits left visible | strict: none visible | chars: share of letters/digits redacted
  values: every mention of the value protected | tickets: every item of this type in the ticket protected

by predicted type  spans touch PII token prec standalone tok share of loss
PERSON_NAME         1778      98.8       98.6             44           6.2
INFRASTRUCTURE      1429      93.7       94.5            356          50.2
EMAIL                399      93.7       93.8            100          14.1
PHONE                350      98.6       99.0              9           1.3
GOVERNMENT_ID        299      61.5       64.4            125          17.6
FINANCIAL            278      88.5       94.9             38           5.4
CREDENTIAL           207      95.2       96.2             27           3.8
ORGANISATION_ID      177     100.0      100.0              0           0.0
ADDRESS              143      99.3       97.7             12           1.7
DATE_OF_BIRTH         50     100.0       99.2              2           0.3
  touch PII: spans overlapping any gold item | token prec: redacted tokens that are PII or spill

by source (top 15 by loss)  spans touch PII token prec standalone tok
regex:ipv4                    435      79.8       79.8            352
regex:email                   399      93.7       93.8            100
regex:rnokpp                  163      63.8       63.8             59
regex:ua_document_series       67      31.3       38.7             46
regex:ua_name_patronymic      652      96.6       96.6             44
regex:payment_card            135      77.8       89.7             36
regex:secret_assignment        55      81.8       87.3             27
regex:ua_unzr                  44      77.3       77.3             20
regex:ua_address              128      99.2       97.5             12
regex:intl_phone               44      97.7       97.4              5
regex:internal_hostname       994      99.8       99.9              4
regex:ua_phone_intl           182      98.9       99.5              2
regex:iban                    143      98.6       99.5              2
regex:ua_phone_local          124      98.4       99.5              2
regex:date_of_birth            50     100.0       99.2              2

slice hard: - 32.1% (n=11647)   test_data 60.4% (n=225)   url 50.0% (n=192)   identifier 0.0% (n=191)   path 0.0% (n=110)   url, personal part only 0.0% (n=96)

slice origin: cast 15.4% (n=5684)   model 37.3% (n=3812)   planned 58.5% (n=2869)

slice kind: identifier_name 0.0% (n=205)   edrpou 95.7% (n=185)   path_login 0.0% (n=170)   hostname 100.0% (n=159)   phone 100.0% (n=152)   dob 31.5% (n=146)   address 0.0% (n=135)   email_work 100.0% (n=101)   iban 100.0% (n=96)   url_user_id 50.0% (n=96)   card 100.0% (n=88)   public_ip 100.0% (n=83)   client_id 0.0% (n=81)   private_ip 100.0% (n=81)   email_personal 100.0% (n=80)   rnokpp 98.7% (n=77)   contract 0.0% (n=76)   url_uuid 56.1% (n=57)   user_id 0.0% (n=51)   end_user_ip 100.0% (n=44)   test_data_phone 100.0% (n=39)   url_email 52.6% (n=38)   id_card 67.6% (n=37)   conn_string 100.0% (n=35)   test_data_dob 9.1% (n=33)   unzr 0 of 25 missed   foreign_passport 23 of 23 missed   handle 23 of 23 missed   test_data_address 23 of 23 missed   url_login 15 of 23 missed   driver_licence 22 of 22 missed   gitlab_token 1 of 21 missed   passport_book 0 of 21 missed   test_data_email_work 0 of 21 missed   test_data_user_id 20 of 20 missed   telegram_token 0 of 18 missed   advertising_id 17 of 17 missed   github_token 0 of 17 missed   test_data_rnokpp 0 of 17 missed   customer_uuid 16 of 16 missed   aws_key 0 of 15 missed   google_api_key 0 of 15 missed   push_token 11 of 15 missed   ipv6 14 of 14 missed   jwt 0 of 14 missed   test_data_card 0 of 13 missed   test_data_iban 0 of 13 missed   password_config 9 of 12 missed   password_prose 3 of 12 missed   test_data_end_user_ip 0 of 12 missed   slack_webhook 0 of 11 missed   bearer 1 of 10 missed   imei 9 of 10 missed   test_data_driver_licence 10 of 10 missed   stripe_key 0 of 9 missed   test_data_email_personal 0 of 9 missed   test_data_unzr 0 of 9 missed   mac 8 of 8 missed   test_data_imei 3 of 3 missed   test_data_foreign_passport 2 of 2 missed   test_data_passport_book 1 of 1 missed

slice language: uk+en 32.6% (n=7469)   uk 32.2% (n=1735)   uk+ru/surzhyk 29.9% (n=805)   ru+en 26.8% (n=620)   en+uk 31.1% (n=604)   en 33.7% (n=588)   uk+ru-quote 34.9% (n=544)

slice generator: gemini 32.4% (n=11229)   claude 29.8% (n=1136)

decoys destroyed (a standalone token redacted; +s = only spill, free), by kind:
unplanned/adjudicated 54/863   order 0/292   invoice 0/194   example_email 0/138   doc_placeholder 85/137   phone_mask 0/135   role_email 0/129   order_no 18/126   datacenter 0/125   np_branch 0/119   masked_card 0/109   other_date 0/105   hotline 0/97   version 35/96   company_founded 0/93   test_user 0/91   txn_id 9/89   iban_placeholder 0/86   request_id 0/84   unplanned/llm 0/81   service_account 0/78   test_card 0/78   unix_ts 0/76   product 0/75   broadcast_mac 0/65   ussd 0/65   commit_sha 0/64   company_bot 0/64   trace_id 0/61   emulator_imei 19/60   sample_name 22/55   public_site 0/54   public_dns 0/50   doc_ip 0/49   loopback 0/48   aws_example 0/47   cdn_ip 46/46   placeholder 5/46   env_ref 1/35   famous 1/34   common_noun 0/16   unplanned/review_fix 2/3

type confusion (gold -> predicted, top 10): ONLINE_ID->INFRASTRUCTURE 119, ONLINE_ID->CREDENTIAL 4, ONLINE_ID->FINANCIAL 1, CREDENTIAL->EMAIL 1

threshold sweep on this split (* = best within budget here; ^ = threshold used)
        t  R mac  R mic  sa FPR  spill   prec   safe
*^  0.500   57.8   32.1   0.18%  0.06%   95.3    3.1
    1.000   42.7   20.1   0.05%  0.04%   97.0    1.9

calibration (share of predicted spans touching gold PII, by score): 0.5–0.6 90.1% (n=1891)  0.9–1.0 96.5% (n=3219)
candidate ranking (every predicted span; positive = touches gold PII; 4810 pos / 300 neg): ROC AUC  63.5 [58.7–67.9]   average precision  95.7 [94.7–96.6]
```
